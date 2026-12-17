from ml_service.config.models import CameraConfig, CountingZoneConfig, TrackedPerson
from ml_service.counting.line_counter import LineCrossingCounter


def _make_config() -> CameraConfig:
    return CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="Gate",
        rtsp_url="rtsp://fake/stream",
        zones=[
            CountingZoneConfig(
                zone_id=1,
                zone_name="Main Gate",
                p1=(0.0, 0.5),
                p2=(1.0, 0.5),
                positive_cross_event="ENTRY",
                negative_cross_event="EXIT",
                cooldown_sec=3.0,
            )
        ],
    )


def _person(tid: int, x: float, y: float) -> TrackedPerson:
    return TrackedPerson(
        tracking_id=tid,
        bbox=(0.0, 0.0, 10.0, 10.0),
        confidence=0.9,
        foot_point_norm=(x, y),
    )


def test_line_crossing_entry_exit_and_cooldown() -> None:
    counter = LineCrossingCounter(_make_config())

    # Frame 1: person 7 starts above line (y=0.3)
    assert counter.update([_person(7, 0.5, 0.3)], now_mono=1.0) == []
    assert counter.stats.in_frame == 1

    # Frame 2: crosses downward to y=0.7 -> ENTRY
    events = counter.update([_person(7, 0.5, 0.7)], now_mono=1.2)
    assert len(events) == 1
    assert events[0].event_type == "ENTRY"
    assert counter.stats.entries == 1
    assert counter.stats.net_occupancy == 1

    # Frame 3: oscillates back across within cooldown (t=2.0 < 1.2 + 3.0) -> ignored
    events = counter.update([_person(7, 0.5, 0.4)], now_mono=2.0)
    assert events == []

    # Frame 4: moves back to 0.6 while still in cooldown (t=2.5 < 1.2 + 3.0), then exits at t=6.0
    assert counter.update([_person(7, 0.5, 0.6)], now_mono=2.5) == []
    events = counter.update([_person(7, 0.5, 0.4)], now_mono=6.0)
    assert len(events) == 1
    assert events[0].event_type == "EXIT"
    assert counter.stats.exits == 1
    assert counter.stats.net_occupancy == 0
    assert counter.zone_stats[1].entries == 1
    assert counter.zone_stats[1].exits == 1
