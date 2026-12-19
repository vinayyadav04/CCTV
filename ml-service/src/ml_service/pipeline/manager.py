"""Dynamic multi-camera StreamManager supporting live hot-reload without CLI restarts."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse, urlunparse
import yaml

import cv2
import numpy as np
import psutil

from ml_service.config.credentials import CredentialVault
from ml_service.config.models import (
    CameraConfig,
    ConnectionStatus,
    CountingZoneConfig,
    FramePacket,
    TopologyConfig,
)
from ml_service.ingestion.frame_queue import BoundedLatestFrameQueue
from ml_service.ingestion.rtsp_worker import CaptureFactory, RtspStreamWorker, default_capture_factory
from ml_service.pipeline.processor import FrameProcessor
from ml_service.storage.sqlite_store import SqliteOccupancyStore
from ml_service.tracking.global_registry import GlobalTrackerRegistry
from ml_service.tracking.reid import ReIdEmbedder

logger = logging.getLogger(__name__)


def mask_rtsp_url(url: str) -> str:
    """Mask embedded username/password in RTSP URLs for safe API/UI display."""
    if not url.lower().startswith("rtsp://"):
        return url
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        netloc = f"***:***@{host}{port}"
        return urlunparse(parsed._replace(netloc=netloc))
    return url


@dataclass
class _ManagedCamera:
    config: CameraConfig
    queue: BoundedLatestFrameQueue
    worker: RtspStreamWorker | None
    processor: FrameProcessor
    stop_event: threading.Event
    thread: threading.Thread
    paused: bool = False
    step_once: bool = False
    latest_jpeg: bytes | None = None
    latest_raw_jpeg: bytes | None = None
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    frame_times: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    is_browser: bool = False
    last_external_frame: datetime | None = None
    external_frame_count: int = 0
    last_viewer_at: float = 0.0
    latest_grid_jpeg: bytes | None = None


class StreamManager:
    """Manages a dynamic fleet of camera workers and processors with hot-reload."""

    def __init__(
        self,
        config_path: Path | None = None,
        enable_detect: bool = True,
        capture_factory: CaptureFactory = default_capture_factory,
        db_path: Path | None = None,
        snapshot_interval_sec: float = 30.0,
    ) -> None:
        self._config_path = config_path
        self._vault = CredentialVault(config_path.parent / ".cred.key") if config_path is not None else None
        self._enable_detect = enable_detect
        self._capture_factory = capture_factory
        self._lock = threading.RLock()
        self._cameras: dict[int, _ManagedCamera] = {}
        self._configs: dict[int, CameraConfig] = {}
        default_reid_model = Path(__file__).resolve().parents[3] / "models" / "osnet_x0_25.onnx"
        self.reid_embedder = ReIdEmbedder(default_reid_model if default_reid_model.is_file() else None)
        logger.info("ReID embedder backend: %s", self.reid_embedder.backend)
        self.global_registry = GlobalTrackerRegistry()
        self.store = SqliteOccupancyStore(db_path) if db_path is not None else None
        self._snapshot_interval = snapshot_interval_sec
        self._snapshot_stop = threading.Event()
        self._snapshot_thread: threading.Thread | None = None

    def load_and_start(self) -> None:
        if self._config_path is not None and self._config_path.exists():
            with self._config_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            if "topology" in raw and isinstance(raw["topology"], dict):
                self.global_registry.update_topology(TopologyConfig(**raw["topology"]))
            for item in raw.get("cameras", []):
                if self._vault is not None and isinstance(item, dict) and "rtsp_url" in item:
                    item["rtsp_url"] = self._vault.decrypt_rtsp_url(str(item["rtsp_url"]))
                cfg = CameraConfig(**item)
                self.add_or_update_camera(cfg, persist=False)
        if self.store is not None and (self._snapshot_thread is None or not self._snapshot_thread.is_alive()):
            self._snapshot_stop.clear()
            self._snapshot_thread = threading.Thread(
                target=self._snapshot_loop,
                name="sqlite-snapshotter",
                daemon=True,
            )
            self._snapshot_thread.start()

    def save_config(self) -> None:
        if self._config_path is None:
            return
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            cams_dump = []
            for _, cfg in sorted(self._configs.items()):
                d = cfg.model_dump(mode="json")
                if self._vault is not None:
                    d["rtsp_url"] = self._vault.encrypt_rtsp_url(d["rtsp_url"])
                cams_dump.append(d)
            payload = {
                "cameras": cams_dump,
                "topology": self.global_registry.get_topology().model_dump(mode="json"),
            }
        with self._config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(payload, fh, sort_keys=False)

    def add_or_update_camera(self, cfg: CameraConfig, persist: bool = True) -> None:
        old_managed: _ManagedCamera | None = None
        with self._lock:
            old_managed = self._detach_camera_locked(cfg.camera_id)
            self._configs[cfg.camera_id] = cfg
            if cfg.is_active:
                self._start_camera_locked(cfg)
        if old_managed is not None:
            self._join_detached_camera(old_managed)
        if persist:
            self.save_config()

    def update_zones(
        self,
        camera_id: int,
        zones: list[CountingZoneConfig],
        persist: bool = True,
    ) -> bool:
        """Hot-update counting zones in-place without dropping the RTSP stream."""
        with self._lock:
            cfg = self._configs.get(camera_id)
            if cfg is None:
                return False
            cfg.zones = list(zones)
            managed = self._cameras.get(camera_id)
            if managed is not None:
                managed.config.zones = list(zones)
                valid_ids = {z.zone_id for z in zones}
                for zid in [k for k in managed.processor.counter.zone_stats if k not in valid_ids]:
                    managed.processor.counter.zone_stats.pop(zid, None)
                for z in zones:
                    managed.processor.counter._ensure_zone_stat(z)
                managed.processor.rerender_last()
        if persist:
            self.save_config()
        return True

    def remove_camera(self, camera_id: int, persist: bool = True) -> bool:
        old_managed: _ManagedCamera | None = None
        with self._lock:
            existed = camera_id in self._configs
            old_managed = self._detach_camera_locked(camera_id)
            self._configs.pop(camera_id, None)
        if old_managed is not None:
            self._join_detached_camera(old_managed)
        if persist and existed:
            self.save_config()
        return existed

    def set_paused(self, camera_id: int, paused: bool) -> bool:
        with self._lock:
            managed = self._cameras.get(camera_id)
            if managed is None:
                return False
            managed.paused = paused
            return True

    def step_frame(self, camera_id: int) -> bool:
        with self._lock:
            managed = self._cameras.get(camera_id)
            if managed is None:
                return False
            managed.paused = True
            managed.step_once = True
            return True

    def stop_all(self) -> None:
        self._snapshot_stop.set()
        if self._snapshot_thread and self._snapshot_thread.is_alive():
            self._snapshot_thread.join(timeout=2.0)
        detached: list[_ManagedCamera] = []
        with self._lock:
            for cid in list(self._cameras.keys()):
                m = self._detach_camera_locked(cid)
                if m is not None:
                    detached.append(m)
        for m in detached:
            self._join_detached_camera(m)
        if self.store is not None:
            self.store.close()

    def _snapshot_loop(self) -> None:
        while not self._snapshot_stop.wait(timeout=self._snapshot_interval):
            if self.store is None:
                continue
            summary = self.get_occupancy_summary()
            floor_map = {f["floor_id"]: f["occupancy"] for f in summary["floors"]}
            self.store.record_history_snapshot(floor_map)
            with self._lock:
                for cid, managed in self._cameras.items():
                    if managed.worker is not None:
                        h = managed.worker.health_snapshot()
                        st = h.status.value
                        lf = h.last_frame_received
                        dr = h.dropped_frames
                    else:
                        is_live = (
                            managed.last_external_frame is not None
                            and (datetime.now(timezone.utc) - managed.last_external_frame).total_seconds() < 5.0
                        )
                        st = ConnectionStatus.ONLINE.value if is_live else ConnectionStatus.OFFLINE.value
                        lf = managed.last_external_frame
                        _, _, dr = managed.queue.stats
                    self.store.upsert_camera_health(
                        camera_id=cid,
                        status=st,
                        last_frame=lf,
                        dropped_frames=dr,
                    )

    def _start_camera_locked(self, cfg: CameraConfig) -> None:
        queue = BoundedLatestFrameQueue(max_size=cfg.queue_size)
        proc = FrameProcessor(
            config=cfg,
            enable_detect=self._enable_detect,
            global_registry=self.global_registry,
            reid_embedder=self.reid_embedder,
        )
        is_browser = cfg.rtsp_url.strip().lower().startswith("browser:")

        worker: RtspStreamWorker | None = None
        if not is_browser:
            def _on_alert(_cid: int, msg: str, _proc: FrameProcessor = proc) -> None:
                if "-> ONLINE" in msg:
                    _proc.reset_on_reconnect()

            worker = RtspStreamWorker(
                config=cfg,
                queue=queue,
                capture_factory=self._capture_factory,
                on_alert=_on_alert,
            )

        stop_event = threading.Event()
        managed = _ManagedCamera(
            config=cfg,
            queue=queue,
            worker=worker,
            processor=proc,
            stop_event=stop_event,
            thread=threading.Thread(target=lambda: None),
            is_browser=is_browser,
        )
        t = threading.Thread(
            target=self._process_loop,
            args=(managed,),
            name=f"proc-cam-{cfg.camera_id}",
            daemon=True,
        )
        managed.thread = t
        self._cameras[cfg.camera_id] = managed
        if worker is not None:
            worker.start()
        t.start()

    def push_external_frame(self, camera_id: int, jpeg_bytes: bytes) -> bool:
        """Decode an incoming browser JPEG frame and push it into the camera's queue."""
        with self._lock:
            managed = self._cameras.get(camera_id)
            if managed is None:
                return False
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return False
        now_utc = datetime.now(timezone.utc)
        managed.last_external_frame = now_utc
        managed.external_frame_count += 1
        managed.queue.push(
            FramePacket(
                camera_id=camera_id,
                frame_index=managed.external_frame_count,
                captured_at=now_utc,
                frame=frame,
            )
        )
        return True

    def _detach_camera_locked(self, camera_id: int) -> _ManagedCamera | None:
        managed = self._cameras.pop(camera_id, None)
        if managed is None:
            return None
        managed.stop_event.set()
        return managed

    @staticmethod
    def _join_detached_camera(managed: _ManagedCamera) -> None:
        if managed.worker is not None:
            managed.worker.stop(timeout=3.0)
        if managed.thread.is_alive():
            managed.thread.join(timeout=3.0)

    def _process_loop(self, managed: _ManagedCamera) -> None:
        while not managed.stop_event.is_set():
            if managed.paused and not managed.step_once:
                time.sleep(0.05)
                continue
            packet = managed.queue.pop_latest(timeout=0.1)
            if packet is None:
                continue
            managed.step_once = False
            is_viewed = (
                managed.latest_raw_jpeg is None
                or (time.monotonic() - managed.last_viewer_at) < 5.0
            )
            res = managed.processor.process(
                packet.frame,
                captured_at=packet.captured_at,
                now_mono=packet.captured_at.timestamp(),
                render=is_viewed,
                paused=managed.paused,
            )
            managed.latencies_ms.append(res.latency_ms)
            managed.frame_times.append(time.monotonic())
            if res.events and self.store is not None:
                self.store.enqueue_events(res.events)
            if is_viewed:
                ok_raw, buf_raw = cv2.imencode(".jpg", packet.frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_raw:
                    managed.latest_raw_jpeg = buf_raw.tobytes()
                if res.rendered_pane is not None:
                    ok_ann, buf_ann = cv2.imencode(".jpg", res.rendered_pane, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok_ann:
                        managed.latest_jpeg = buf_ann.tobytes()
                    # Downscaled thumbnail for multiplexed /ws/grid
                    pane = res.rendered_pane
                    ph, pw = pane.shape[:2]
                    if pw > 480:
                        thumb = cv2.resize(pane, (480, max(1, int(ph * (480.0 / pw)))), interpolation=cv2.INTER_AREA)
                    else:
                        thumb = pane
                    ok_grid, buf_grid = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 68])
                    if ok_grid:
                        managed.latest_grid_jpeg = buf_grid.tobytes()

    def get_snapshot_jpeg(self, camera_id: int, raw: bool = True) -> bytes | None:
        managed = self._cameras.get(camera_id)
        if managed is None:
            return None
        managed.last_viewer_at = time.monotonic()
        return managed.latest_raw_jpeg if raw else (managed.latest_jpeg or managed.latest_raw_jpeg)

    def get_grid_thumbnail_jpeg(self, camera_id: int) -> bytes | None:
        managed = self._cameras.get(camera_id)
        if managed is None:
            return None
        managed.last_viewer_at = time.monotonic()
        return managed.latest_grid_jpeg or managed.latest_jpeg or managed.latest_raw_jpeg

    def list_cameras(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for cid, cfg in sorted(self._configs.items()):
                managed = self._cameras.get(cid)
                if managed is not None:
                    if managed.worker is not None:
                        h = managed.worker.health_snapshot()
                        status = h.status.value
                        dropped = h.dropped_frames
                    else:
                        is_live = (
                            managed.last_external_frame is not None
                            and (datetime.now(timezone.utc) - managed.last_external_frame).total_seconds() < 5.0
                        )
                        status = ConnectionStatus.ONLINE.value if is_live else ConnectionStatus.OFFLINE.value
                        _, _, dropped = managed.queue.stats
                    s = managed.processor.counter.stats
                    latency = round(managed.processor.last_latency_ms, 1)
                    avg_latency = round(
                        sum(managed.latencies_ms) / len(managed.latencies_ms), 1
                    ) if managed.latencies_ms else 0.0
                    if len(managed.frame_times) >= 2:
                        span = managed.frame_times[-1] - managed.frame_times[0]
                        actual_fps = round((len(managed.frame_times) - 1) / span, 1) if span > 0 else 0.0
                    else:
                        actual_fps = 0.0
                    core_load_pct = round(min(100.0 * (psutil.cpu_count() or 1), (avg_latency * actual_fps) / 10.0), 1)
                    zones_stats = [
                        {
                            "zone_id": zs.zone_id,
                            "zone_name": zs.zone_name,
                            "entries": zs.entries,
                            "exits": zs.exits,
                        }
                        for zs in managed.processor.counter.zone_stats.values()
                    ]
                    in_cnt, out_cnt, occ = s.entries, s.exits, s.net_occupancy
                    curr_in, curr_out = s.currently_in, s.currently_out
                    in_frame = s.in_frame
                else:
                    status = "DISABLED" if not cfg.is_active else ConnectionStatus.OFFLINE.value
                    dropped = 0
                    latency = 0.0
                    avg_latency = 0.0
                    actual_fps = 0.0
                    core_load_pct = 0.0
                    zones_stats = []
                    in_cnt = out_cnt = occ = curr_in = curr_out = in_frame = 0

                items.append(
                    {
                        "camera_id": cfg.camera_id,
                        "mall_id": cfg.mall_id,
                        "floor_id": cfg.floor_id,
                        "camera_name": cfg.camera_name,
                        "rtsp_url_masked": mask_rtsp_url(cfg.rtsp_url),
                        "camera_location": cfg.camera_location,
                        "camera_role": cfg.camera_role,
                        "is_active": cfg.is_active,
                        "inference_fps": cfg.inference_fps,
                        "model_name": cfg.model_name,
                        "anchor": cfg.anchor,
                        "stabilization_mode": cfg.stabilization_mode,
                        "conf_threshold": cfg.conf_threshold,
                        "imgsz": cfg.imgsz,
                        "status": status,
                        "paused": managed.paused if managed is not None else False,
                        "dropped_frames": dropped,
                        "latency_ms": latency,
                        "avg_latency_ms": avg_latency,
                        "actual_fps": actual_fps,
                        "core_load_pct": core_load_pct,
                        "in_frame": in_frame,
                        "entries": in_cnt,
                        "exits": out_cnt,
                        "occupancy": occ,
                        "currently_in": curr_in,
                        "currently_out": curr_out,
                        "zones": [z.model_dump(mode="json") for z in cfg.zones],
                        "zone_stats": zones_stats,
                    }
                )
            return items

    def get_compute_metrics(self) -> dict[str, Any]:
        """Return live system CPU/RAM and per-camera compute utilization."""
        proc = psutil.Process()
        mem_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        vm = psutil.virtual_memory()
        cpu_pct = round(psutil.cpu_percent(interval=None), 1)
        cpu_cores = psutil.cpu_count(logical=True) or 4

        cams = self.list_cameras()
        total_actual_fps = round(sum(c["actual_fps"] for c in cams), 1)
        active_latencies = [c["avg_latency_ms"] for c in cams if c["avg_latency_ms"] > 0]
        mean_latency = round(sum(active_latencies) / len(active_latencies), 1) if active_latencies else 0.0

        # Estimate max simultaneous cameras on this machine from measured per-frame latency
        est_max_fps = round((1000.0 / mean_latency) * 0.85, 1) if mean_latency > 0 else 0.0
        avg_target_fps = (
            sum(c["inference_fps"] for c in cams) / len(cams)
            if cams
            else 10.0
        )
        est_max_cams = int(est_max_fps // max(1.0, avg_target_fps)) if est_max_fps > 0 else 0

        return {
            "cpu_percent": cpu_pct,
            "cpu_cores": cpu_cores,
            "process_ram_mb": mem_rss_mb,
            "system_ram_used_gb": round(vm.used / (1024 ** 3), 2),
            "system_ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "system_ram_percent": round(vm.percent, 1),
            "accelerator": "CPU",
            "total_actual_fps": total_actual_fps,
            "mean_latency_ms": mean_latency,
            "est_max_fps_this_host": est_max_fps,
            "est_max_cams_this_host": est_max_cams,
            "cameras": [
                {
                    "camera_id": c["camera_id"],
                    "camera_name": c["camera_name"],
                    "model_name": c["model_name"],
                    "imgsz": c["imgsz"],
                    "target_fps": c["inference_fps"],
                    "actual_fps": c["actual_fps"],
                    "avg_latency_ms": c["avg_latency_ms"],
                    "core_load_pct": c["core_load_pct"],
                    "status": c["status"],
                }
                for c in cams
            ],
        }

    def get_occupancy_summary(self) -> dict[str, Any]:
        cams = self.list_cameras()
        floors: dict[int, dict[str, int]] = {}
        total_in = 0
        total_out = 0
        total_occ = 0
        online = 0
        for c in cams:
            fid = c["floor_id"]
            f = floors.setdefault(fid, {"floor_id": fid, "entries": 0, "exits": 0, "occupancy": 0})
            f["entries"] += c["entries"]
            f["exits"] += c["exits"]
            f["occupancy"] += c["occupancy"]
            total_in += c["entries"]
            total_out += c["exits"]
            total_occ += c["occupancy"]
            if c["status"] == "ONLINE":
                online += 1
        return {
            "total_cameras": len(cams),
            "online_cameras": online,
            "total_in": total_in,
            "total_out": total_out,
            "total_occupancy": total_occ,
            "deduplicated_active_visitors": self.global_registry.get_deduplicated_active_count(),
            "floors": list(floors.values()),
        }

    def get_topology(self) -> dict[str, Any]:
        return self.global_registry.get_topology().model_dump(mode="json")

    def update_topology(self, topology: TopologyConfig) -> dict[str, Any]:
        self.global_registry.update_topology(topology)
        self.save_config()
        return self.get_topology()

    def test_stream(self, rtsp_url: str) -> dict[str, Any]:
        """Probe a stream URL and return resolution + base64 JPEG snapshot."""
        cap = None
        try:
            cap = self._capture_factory(rtsp_url)
            if not cap.isOpened():
                return {"ok": False, "error": f"Unable to open stream: {mask_rtsp_url(rtsp_url)}"}
            ok, frame = cap.read()
            if not ok or frame is None:
                return {"ok": False, "error": "Stream opened, but failed to decode a frame."}
            h, w = frame.shape[:2]
            enc_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64 = base64.b64encode(buf.tobytes()).decode("ascii") if enc_ok else ""
            return {"ok": True, "width": w, "height": h, "snapshot_b64": b64}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
