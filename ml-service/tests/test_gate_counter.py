from ml_service.config.models import CameraConfig, CountingZoneConfig, TrackedPerson
from ml_service.counting.gate_counter import DualLineGateCounter


def _cfg(min_hits: int = 3) -> CameraConfig:
    return CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="Gate",
        rtsp_url="unused",
        min_track_hits=min_hits,
        zones=[
            CountingZoneConfig(
                zone_id=1,
                zone_name="Entrance 1",
                p1=(0.0, 0.5),
                p2=(1.0, 0.5),
                gate_half_depth=0.04,
                cooldown_sec=2.0,
            )
        ],
    )


def _p(tid: int, y: float) -> TrackedPerson:
    return TrackedPerson(tid, (0.0, 0.0, 20.0, 40.0), 0.9, (0.5, y))


def test_dual_line_gate_ignores_hovering_and_counts_full_traversal() -> None:
    counter = DualLineGateCounter(_cfg(min_hits=3))

    # Person 1 starts outside (y=0.40) and hovers inside gate (y=0.48, 0.52) -> 0 counts
    assert counter.update([_p(1, 0.40)], now_mono=1.0) == []
    assert counter.stats.currently_out == 1
    assert counter.stats.currently_in == 0
    assert counter.update([_p(1, 0.48)], now_mono=1.1) == []
    assert counter.update([_p(1, 0.52)], now_mono=1.2) == []
    assert counter.update([_p(1, 0.47)], now_mono=1.3) == []
    assert counter.stats.entries == 0

    # Crosses fully past inner line (y=0.58 > 0.54) -> ENTRY
    evs = counter.update([_p(1, 0.58)], now_mono=1.4)
    assert len(evs) == 1
    assert evs[0].event_type == "ENTRY"
    assert counter.stats.entries == 1

    # Reconnect reset clears transient state without zeroing totals
    counter.reset_transient()
    assert counter.stats.entries == 1


def test_dual_line_gate_filters_short_lived_blips() -> None:
    counter = DualLineGateCounter(_cfg(min_hits=3))
    # Only 2 frames total -> below min_track_hits=3 -> ignored
    assert counter.update([_p(9, 0.40)], now_mono=1.0) == []
    assert counter.update([_p(9, 0.60)], now_mono=1.1) == []
    assert counter.stats.entries == 0


def test_multi_gate_diagonal_and_vertical_simultaneous() -> None:
    cfg = CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="MultiGate",
        rtsp_url="unused",
        min_track_hits=2,
        zones=[
            CountingZoneConfig(
                zone_id=1,
                zone_name="Vertical Gate",
                p1=(0.25, 0.1),
                p2=(0.25, 0.9),
                gate_half_depth=0.03,
            ),
            CountingZoneConfig(
                zone_id=2,
                zone_name="Diagonal Gate",
                p1=(0.55, 0.2),
                p2=(0.90, 0.8),
                gate_half_depth=0.03,
            ),
        ],
    )
    counter = DualLineGateCounter(cfg)

    # Person 1 crosses vertical gate left -> right (x=0.18 -> 0.32)
    # Person 2 crosses diagonal gate across (0.60, 0.60) -> (0.85, 0.35)
    counter.update(
        [
            TrackedPerson(1, (0, 0, 10, 20), 0.9, (0.18, 0.50)),
            TrackedPerson(2, (0, 0, 10, 20), 0.9, (0.60, 0.60)),
        ],
        now_mono=1.0,
    )
    evs = counter.update(
        [
            TrackedPerson(1, (0, 0, 10, 20), 0.9, (0.32, 0.50)),
            TrackedPerson(2, (0, 0, 10, 20), 0.9, (0.85, 0.35)),
        ],
        now_mono=1.2,
    )
    assert len(evs) == 2
    assert counter.zone_stats[1].entries + counter.zone_stats[1].exits == 1
    assert counter.zone_stats[2].entries + counter.zone_stats[2].exits == 1
