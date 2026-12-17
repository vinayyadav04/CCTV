import cv2
import numpy as np

from ml_service.config.models import CameraConfig, CountingZoneConfig, TrackedPerson
from ml_service.counting.line_counter import LineCrossingCounter
from ml_service.stabilization.homography import HomographyStabilizer


def _textured_frame(w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(120):
        x = int(rng.integers(0, w - 30))
        y = int(rng.integers(0, h - 30))
        cw = int(rng.integers(10, 40))
        ch = int(rng.integers(10, 40))
        color = tuple(int(c) for c in rng.integers(40, 240, size=3))
        cv2.rectangle(img, (x, y), (x + cw, y + ch), color, -1)
    return img


def test_homography_stabilizer_tracks_pan_and_detects_out_of_view() -> None:
    ref = _textured_frame()
    stabilizer = HomographyStabilizer(downscale_width=320, min_inliers=12)

    person_ref = TrackedPerson(
        tracking_id=1,
        bbox=(280.0, 120.0, 360.0, 280.0),
        confidence=0.9,
        foot_point_norm=(0.5, 0.55),
    )
    assert stabilizer.set_reference(ref, [person_ref]) is True

    # Simulate camera panning right by 32 px and down by 18 px
    m = np.float32([[1, 0, -32], [0, 1, -18]])
    panned = cv2.warpAffine(ref, m, (640, 360))
    person_panned = TrackedPerson(
        tracking_id=1,
        bbox=(248.0, 102.0, 328.0, 262.0),
        confidence=0.9,
        foot_point_norm=(0.5 - 32 / 640.0, 0.55 - 18 / 360.0),
    )

    res = stabilizer.estimate(panned, [person_panned])
    assert res.is_locked is True
    assert res.h_curr_to_ref is not None

    # Static point that moved in screen space should project back near (0.5, 0.55)
    proj = stabilizer.project_norm_point(person_panned.foot_point_norm, res.h_curr_to_ref)
    assert abs(proj[0] - 0.5) < 0.02
    assert abs(proj[1] - 0.55) < 0.02

    # Completely blank frame -> OUT_OF_VIEW
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    out_res = stabilizer.estimate(blank, [])
    assert out_res.is_locked is False
    assert out_res.status_label == "OUT_OF_VIEW"


def test_counter_suppresses_events_when_out_of_view() -> None:
    cfg = CameraConfig(
        camera_id=1,
        mall_id=1,
        floor_id=1,
        camera_name="Moving",
        rtsp_url="webcam:0",
        zones=[
            CountingZoneConfig(
                zone_id=1,
                zone_name="Gate",
                p1=(0.5, 0.0),
                p2=(0.5, 1.0),
            )
        ],
    )
    counter = LineCrossingCounter(cfg)
    p_left = TrackedPerson(1, (0, 0, 10, 10), 0.9, (0.3, 0.5))
    p_right = TrackedPerson(1, (0, 0, 10, 10), 0.9, (0.7, 0.5))

    counter.update([p_left], now_mono=1.0, zone_active=True)
    # Camera pans out of view, then returns with person on right -> must NOT count
    assert counter.update([p_right], now_mono=1.5, zone_active=False) == []
    assert counter.update([p_right], now_mono=2.0, zone_active=True) == []
    assert counter.stats.entries == 0
