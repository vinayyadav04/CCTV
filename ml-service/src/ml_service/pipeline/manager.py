"""Dynamic multi-camera StreamManager supporting live hot-reload without CLI restarts."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse, urlunparse
import yaml

import cv2

from ml_service.config.models import CameraConfig, ConnectionStatus, CountingZoneConfig
from ml_service.ingestion.frame_queue import BoundedLatestFrameQueue
from ml_service.ingestion.rtsp_worker import CaptureFactory, RtspStreamWorker, default_capture_factory
from ml_service.pipeline.processor import FrameProcessor
from ml_service.storage.sqlite_store import SqliteOccupancyStore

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
    worker: RtspStreamWorker
    processor: FrameProcessor
    stop_event: threading.Event
    thread: threading.Thread
    paused: bool = False
    step_once: bool = False
    latest_jpeg: bytes | None = None
    latest_raw_jpeg: bytes | None = None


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
        self._enable_detect = enable_detect
        self._capture_factory = capture_factory
        self._lock = threading.RLock()
        self._cameras: dict[int, _ManagedCamera] = {}
        self._configs: dict[int, CameraConfig] = {}
        self.store = SqliteOccupancyStore(db_path) if db_path is not None else None
        self._snapshot_interval = snapshot_interval_sec
        self._snapshot_stop = threading.Event()
        self._snapshot_thread: threading.Thread | None = None

    def load_and_start(self) -> None:
        if self._config_path is not None and self._config_path.exists():
            with self._config_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            for item in raw.get("cameras", []):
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
            payload = {
                "cameras": [
                    cfg.model_dump(mode="json")
                    for _, cfg in sorted(self._configs.items())
                ]
            }
        with self._config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(payload, fh, sort_keys=False)

    def add_or_update_camera(self, cfg: CameraConfig, persist: bool = True) -> None:
        with self._lock:
            self._stop_camera_locked(cfg.camera_id)
            self._configs[cfg.camera_id] = cfg
            if cfg.is_active:
                self._start_camera_locked(cfg)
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
        with self._lock:
            existed = camera_id in self._configs
            self._stop_camera_locked(camera_id)
            self._configs.pop(camera_id, None)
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
        with self._lock:
            for cid in list(self._cameras.keys()):
                self._stop_camera_locked(cid)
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
                    h = managed.worker.health_snapshot()
                    self.store.upsert_camera_health(
                        camera_id=cid,
                        status=h.status.value,
                        last_frame=h.last_frame_received,
                        dropped_frames=h.dropped_frames,
                    )

    def _start_camera_locked(self, cfg: CameraConfig) -> None:
        queue = BoundedLatestFrameQueue(max_size=cfg.queue_size)
        proc = FrameProcessor(config=cfg, enable_detect=self._enable_detect)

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
        )
        t = threading.Thread(
            target=self._process_loop,
            args=(managed,),
            name=f"proc-cam-{cfg.camera_id}",
            daemon=True,
        )
        managed.thread = t
        self._cameras[cfg.camera_id] = managed
        worker.start()
        t.start()

    def _stop_camera_locked(self, camera_id: int) -> None:
        managed = self._cameras.pop(camera_id, None)
        if managed is None:
            return
        managed.stop_event.set()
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
            res = managed.processor.process(
                packet.frame,
                captured_at=packet.captured_at,
                now_mono=packet.captured_at.timestamp(),
                render=True,
                paused=managed.paused,
            )
            if res.events and self.store is not None:
                self.store.record_events(res.events)
            ok_raw, buf_raw = cv2.imencode(".jpg", packet.frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok_raw:
                managed.latest_raw_jpeg = buf_raw.tobytes()
            if res.rendered_pane is not None:
                ok_ann, buf_ann = cv2.imencode(".jpg", res.rendered_pane, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_ann:
                    managed.latest_jpeg = buf_ann.tobytes()

    def get_snapshot_jpeg(self, camera_id: int, raw: bool = True) -> bytes | None:
        with self._lock:
            managed = self._cameras.get(camera_id)
            if managed is None:
                return None
            return managed.latest_raw_jpeg if raw else (managed.latest_jpeg or managed.latest_raw_jpeg)

    def list_cameras(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for cid, cfg in sorted(self._configs.items()):
                managed = self._cameras.get(cid)
                if managed is not None:
                    h = managed.worker.health_snapshot()
                    s = managed.processor.counter.stats
                    status = h.status.value
                    dropped = h.dropped_frames
                    latency = round(managed.processor.last_latency_ms, 1)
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
            "floors": list(floors.values()),
        }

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
