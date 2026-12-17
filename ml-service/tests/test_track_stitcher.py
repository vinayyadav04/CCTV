from ml_service.config.models import CameraConfig, CountingZoneConfig, TrackedPerson
from ml_service.counting.gate_counter import DualLineGateCounter
from ml_service.tracking.stitcher import TrackStitcher


def test_track_stitcher_bridges_brief_id_drop_across_gate() -> None:
    cfg = CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="Gate",
        rtsp_url="unused",
        min_track_hits=2,
        zones=[
            CountingZoneConfig(
                zone_id=1,
                zone_name="Entrance 1",
                p1=(0.0, 0.5),
                p2=(1.0, 0.5),
                gate_half_depth=0.04,
            )
        ],
    )
    stitcher = TrackStitcher(max_age_sec=1.5, max_dist_norm=0.10)
    counter = DualLineGateCounter(cfg)

    # Track 10 starts outside gate (y=0.40 -> 0.44)
    p1 = stitcher.stitch([TrackedPerson(10, (100, 100, 140, 200), 0.9, (0.5, 0.40))], now_mono=1.0)
    counter.update(p1, now_mono=1.0)
    p2 = stitcher.stitch([TrackedPerson(10, (100, 110, 140, 210), 0.9, (0.5, 0.44))], now_mono=1.1)
    counter.update(p2, now_mono=1.1)

    # Track 10 disappears for 2 frames (occlusion inside gate)
    p_gap = stitcher.stitch([], now_mono=1.2)
    counter.update(p_gap, now_mono=1.2)

    # New ByteTrack ID 99 appears just past inner line (y=0.56) -> stitched back to ID 10!
    p3 = stitcher.stitch([TrackedPerson(99, (100, 130, 140, 230), 0.9, (0.5, 0.56))], now_mono=1.35)
    assert p3[0].tracking_id == 10
    evs = counter.update(p3, now_mono=1.35)
    assert len(evs) == 1
    assert evs[0].event_type == "ENTRY"
