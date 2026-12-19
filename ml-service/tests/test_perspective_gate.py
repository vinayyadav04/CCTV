"""Unit tests for Perspective 3D Floor-Plane Gate Projection."""

from __future__ import annotations

from datetime import datetime, timezone

from ml_service.config.models import (
    CameraConfig,
    CameraHomographyConfig,
    CountingZoneConfig,
    TrackedPerson,
)
from ml_service.counting.gate_counter import DualLineGateCounter
from ml_service.tracking.homography import FloorHomographyMapper


def test_floor_homography_inverse_round_trip() -> None:
    # Tilted trapezoid floor in image space -> 10m x 10m square in floor space
    h_cfg = CameraHomographyConfig(
        camera_id=101,
        zone_group="atrium",
        image_points=[(0.30, 0.40), (0.70, 0.40), (0.95, 0.90), (0.05, 0.90)],
        floor_points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
    )
    mapper = FloorHomographyMapper([h_cfg])
    res = mapper.project(101, (0.50, 0.65))
    assert res is not None
    back = mapper.project_to_image(101, res[1])
    assert back is not None
    assert abs(back[0] - 0.50) < 1e-4
    assert abs(back[1] - 0.65) < 1e-4


def test_perspective_floor_plane_gate_counts_crossing() -> None:
    h_cfg = CameraHomographyConfig(
        camera_id=101,
        zone_group="atrium",
        image_points=[(0.30, 0.40), (0.70, 0.40), (0.95, 0.90), (0.05, 0.90)],
        floor_points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
    )
    mapper = FloorHomographyMapper([h_cfg])
    zone = CountingZoneConfig(
        zone_id=1,
        zone_name="Atrium Gate",
        p1=(0.20, 0.65),
        p2=(0.80, 0.65),
        gate_half_depth=0.02,
        use_floor_plane=True,
        positive_cross_event="ENTRY",
        negative_cross_event="EXIT",
        cooldown_sec=0.0,
    )
    cfg = CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="Atrium",
        rtsp_url="webcam:0",
        min_track_hits=2,
        zones=[zone],
    )
    counter = DualLineGateCounter(cfg)
    t0 = datetime.now(timezone.utc)

    # Person starts on far side (y=0.50), walks toward camera (y=0.80) across the floor gate
    ev1 = counter.update(
        [TrackedPerson(tracking_id=1, bbox=(450, 200, 550, 400), confidence=0.9, foot_point_norm=(0.50, 0.50))],
        timestamp=t0,
        now_mono=1.0,
        floor_mapper=mapper,
    )
    assert ev1 == []

    ev2 = counter.update(
        [TrackedPerson(tracking_id=1, bbox=(450, 300, 550, 500), confidence=0.9, foot_point_norm=(0.50, 0.80))],
        timestamp=t0,
        now_mono=2.0,
        floor_mapper=mapper,
    )
    assert len(ev2) == 1
    assert ev2[0].event_type == "ENTRY"
