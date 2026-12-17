from datetime import datetime, timezone

from ml_service.config.models import FramePacket
from ml_service.ingestion.frame_queue import BoundedLatestFrameQueue


def _packet(idx: int) -> FramePacket:
    return FramePacket(
        camera_id=101,
        frame_index=idx,
        captured_at=datetime.now(timezone.utc),
        frame=f"frame-{idx}",
    )


def test_bounded_queue_drops_oldest_when_full() -> None:
    q = BoundedLatestFrameQueue(max_size=2)
    assert q.push(_packet(1)) is False
    assert q.push(_packet(2)) is False
    assert q.push(_packet(3)) is True  # evicts frame 1

    depth, recv, dropped = q.stats
    assert depth == 2
    assert recv == 3
    assert dropped == 1

    latest = q.pop_latest(timeout=0.1)
    assert latest is not None
    assert latest.frame_index == 3

    # frame 2 was skipped when popping latest, so dropped increments to 2
    depth, recv, dropped = q.stats
    assert depth == 0
    assert recv == 3
    assert dropped == 2
