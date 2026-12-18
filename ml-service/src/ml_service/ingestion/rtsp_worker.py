"""RTSP stream ingestion worker with configurable sampling and automatic reconnection."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import threading
import time
from typing import Callable, Protocol

import cv2

from ml_service.config.models import (
    CameraConfig,
    ConnectionStatus,
    FramePacket,
    StreamHealthSnapshot,
)
from ml_service.ingestion.frame_queue import BoundedLatestFrameQueue

logger = logging.getLogger(__name__)


class VideoCaptureProtocol(Protocol):
    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, object]: ...
    def release(self) -> None: ...


CaptureFactory = Callable[[str], VideoCaptureProtocol]


def default_capture_factory(source: str) -> VideoCaptureProtocol:
    """Open an RTSP stream, local webcam ('0' / 'webcam:0'), or local video file."""
    normalized = source.strip().strip('"')
    if normalized.startswith("webcam:"):
        normalized = normalized.split(":", 1)[1].strip()
    if normalized.isdigit():
        cam_idx = int(normalized)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(cam_idx)
        return cap
    if os.path.isfile(normalized):
        return cv2.VideoCapture(normalized)

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    cap = cv2.VideoCapture(normalized, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class RtspStreamWorker:
    """Manages continuous RTSP connection, frame sampling, and health state for one camera."""

    def __init__(
        self,
        config: CameraConfig,
        queue: BoundedLatestFrameQueue,
        capture_factory: CaptureFactory = default_capture_factory,
        on_alert: Callable[[int, str], None] | None = None,
    ) -> None:
        self._config = config
        self._queue = queue
        self._capture_factory = capture_factory
        self._on_alert = on_alert
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        self._status = ConnectionStatus.OFFLINE
        self._received_frames = 0
        self._sampled_frames = 0
        self._decode_errors = 0
        self._reconnect_attempts = 0
        self._last_frame_received: datetime | None = None
        self._last_sampled_at: datetime | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"rtsp-cam-{self._config.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def health_snapshot(self) -> StreamHealthSnapshot:
        _, _, dropped = self._queue.stats
        with self._lock:
            return StreamHealthSnapshot(
                camera_id=self._config.camera_id,
                status=self._status,
                received_frames=self._received_frames,
                sampled_frames=self._sampled_frames,
                dropped_frames=dropped,
                decode_errors=self._decode_errors,
                last_frame_received=self._last_frame_received,
                last_sampled_at=self._last_sampled_at,
                reconnect_attempts=self._reconnect_attempts,
            )

    def _set_status(self, new_status: ConnectionStatus, reason: str = "") -> None:
        with self._lock:
            prev = self._status
            self._status = new_status
        if prev != new_status:
            msg = f"Camera {self._config.camera_id} transitioned {prev.value} -> {new_status.value}"
            if reason:
                msg = f"{msg} ({reason})"
            logger.warning(msg) if new_status != ConnectionStatus.ONLINE else logger.info(msg)
            if self._on_alert:
                self._on_alert(self._config.camera_id, msg)

    def _run_loop(self) -> None:
        backoff = self._config.reconnect_initial_sec
        sample_interval = 1.0 / self._config.inference_fps
        is_local_file = os.path.isfile(self._config.rtsp_url.strip().strip('"'))
        file_frame_delay = 1.0 / max(1, self._config.frame_rate)

        while not self._stop_event.is_set():
            cap: VideoCaptureProtocol | None = None
            try:
                cap = self._capture_factory(self._config.rtsp_url)
                if not cap.isOpened():
                    raise ConnectionError(f"Unable to open stream: {self._config.rtsp_url}")

                self._set_status(ConnectionStatus.ONLINE, "stream connected")
                backoff = self._config.reconnect_initial_sec
                last_sample_mono = 0.0
                last_ok_mono = time.monotonic()
                consecutive_errors = 0

                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    now_mono = time.monotonic()
                    if not ok or frame is None:
                        if is_local_file and hasattr(cap, "set"):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            last_ok_mono = now_mono
                            time.sleep(0.02)
                            continue
                        consecutive_errors += 1
                        with self._lock:
                            self._decode_errors += 1
                        if consecutive_errors >= 50 or (now_mono - last_ok_mono) >= self._config.read_timeout_sec:
                            raise TimeoutError("Stream ended or read timed out")
                        time.sleep(0.01)
                        continue

                    consecutive_errors = 0
                    last_ok_mono = now_mono
                    now_utc = datetime.now(timezone.utc)
                    with self._lock:
                        self._received_frames += 1
                        self._last_frame_received = now_utc
                        frame_idx = self._received_frames

                    if (now_mono - last_sample_mono) >= sample_interval:
                        last_sample_mono = now_mono
                        packet = FramePacket(
                            camera_id=self._config.camera_id,
                            frame_index=frame_idx,
                            captured_at=now_utc,
                            frame=frame,
                        )
                        self._queue.push(packet)
                        with self._lock:
                            self._sampled_frames += 1
                            self._last_sampled_at = now_utc

                    if is_local_file:
                        time.sleep(file_frame_delay)

            except Exception as exc:
                self._set_status(ConnectionStatus.OFFLINE, str(exc))
                with self._lock:
                    self._reconnect_attempts += 1
                if self._stop_event.wait(timeout=backoff):
                    break
                backoff = min(backoff * 2.0, self._config.reconnect_max_sec)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
