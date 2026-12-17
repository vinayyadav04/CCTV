import time

from ml_service.config.models import CameraConfig, ConnectionStatus
from ml_service.ingestion.frame_queue import BoundedLatestFrameQueue
from ml_service.ingestion.rtsp_worker import RtspStreamWorker


class FakeCapture:
    def __init__(self, fail_after: int | None = None, opened: bool = True) -> None:
        self._opened = opened
        self._fail_after = fail_after
        self._reads = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, object]:
        self._reads += 1
        if self._fail_after is not None and self._reads > self._fail_after:
            return False, None
        time.sleep(0.005)
        return True, f"img-{self._reads}"

    def release(self) -> None:
        self._opened = False


def test_worker_reconnects_and_samples_frames() -> None:
    cfg = CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="Test Cam",
        rtsp_url="rtsp://fake/stream",
        inference_fps=20.0,
        queue_size=2,
        reconnect_initial_sec=0.05,
        reconnect_max_sec=0.2,
        read_timeout_sec=0.05,
    )
    queue = BoundedLatestFrameQueue(max_size=2)
    alerts: list[tuple[int, str]] = []
    attempts = {"count": 0}

    def factory(_url: str) -> FakeCapture:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return FakeCapture(opened=False)  # first connection fails
        return FakeCapture(fail_after=None, opened=True)

    worker = RtspStreamWorker(
        config=cfg,
        queue=queue,
        capture_factory=factory,
        on_alert=lambda cid, msg: alerts.append((cid, msg)),
    )
    worker.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = worker.health_snapshot()
            if snap.status == ConnectionStatus.ONLINE and snap.sampled_frames >= 2:
                break
            time.sleep(0.02)

        snap = worker.health_snapshot()
        assert snap.status == ConnectionStatus.ONLINE
        assert snap.reconnect_attempts >= 1
        assert snap.sampled_frames >= 2
        assert any("ONLINE" in msg for _, msg in alerts)
    finally:
        worker.stop()
