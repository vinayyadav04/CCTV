import cv2
import numpy as np

from ml_service.config.models import TrackedPerson
from ml_service.stabilization.adaptive import AdaptiveStabilizer


def _textured_frame(w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(7)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(140):
        x = int(rng.integers(0, w - 30))
        y = int(rng.integers(0, h - 30))
        cw = int(rng.integers(12, 42))
        ch = int(rng.integers(12, 42))
        color = tuple(int(c) for c in rng.integers(40, 240, size=3))
        cv2.rectangle(img, (x, y), (x + cw, y + ch), color, -1)
    return img


def test_adaptive_stabilizer_static_moving_and_out_of_view() -> None:
    ref = _textured_frame()
    stab = AdaptiveStabilizer(downscale_width=320, min_inliers=10, static_threshold_px=1.0)
    person = TrackedPerson(1, (260.0, 100.0, 340.0, 260.0), 0.9, (0.47, 0.52))
    assert stab.set_reference(ref, [person]) is True

    # 1. Identical frame -> STATIC (bypasses affine warp)
    static_res = stab.estimate(ref, [person])
    assert static_res.zone_active is True
    assert static_res.state == "STATIC"
    assert static_res.m_curr_to_ref is None

    # 2. Panned frame -> MOVING (tracks pan accurately)
    m = np.float32([[1, 0, -28], [0, 1, -14]])
    panned = cv2.warpAffine(ref, m, (640, 360))
    panned_person = TrackedPerson(
        1,
        (232.0, 86.0, 312.0, 246.0),
        0.9,
        (0.47 - 28 / 640.0, 0.52 - 14 / 360.0),
    )
    moving_res = stab.estimate(panned, [panned_person])
    assert moving_res.zone_active is True
    assert moving_res.state == "MOVING"
    assert moving_res.m_curr_to_ref is not None

    proj = stab.project_norm_point(panned_person.foot_point_norm, moving_res.m_curr_to_ref)
    assert abs(proj[0] - 0.47) < 0.02
    assert abs(proj[1] - 0.52) < 0.02

    # 3. Blank frame -> OUT_OF_VIEW
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    out_res = stab.estimate(blank, [])
    assert out_res.zone_active is False
    assert out_res.state == "OUT_OF_VIEW"
