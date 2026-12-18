"""Unit tests for Phase G2 FloorHomographyMapper and GlobalTrackerRegistry."""

from __future__ import annotations

import numpy as np

from ml_service.config.models import (
    CameraHomographyConfig,
    CameraLinkConfig,
    TopologyConfig,
    TrackedPerson,
)
from ml_service.tracking.global_registry import GlobalTrackerRegistry
from ml_service.tracking.homography import FloorHomographyMapper


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=64).astype(np.float32)
    return v / np.linalg.norm(v)


def test_floor_homography_projects_overlapping_cameras_to_same_point() -> None:
    # Cam 101 and Cam 102 view the same 10m x 10m floor square from different perspectives
    h101 = CameraHomographyConfig(
        camera_id=101,
        zone_group="lobby",
        image_points=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        floor_points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
    )
    # Cam 102 is rotated 90 degrees / mirrored in image space
    h102 = CameraHomographyConfig(
        camera_id=102,
        zone_group="lobby",
        image_points=[(1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)],
        floor_points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
    )
    mapper = FloorHomographyMapper([h101, h102])

    p1 = mapper.project(101, (0.5, 0.5))
    p2 = mapper.project(102, (0.5, 0.5))
    assert p1 is not None and p2 is not None
    assert p1[0] == "lobby" and p2[0] == "lobby"
    assert abs(p1[1][0] - 5.0) < 1e-4 and abs(p1[1][1] - 5.0) < 1e-4
    assert abs(p2[1][0] - 5.0) < 1e-4 and abs(p2[1][1] - 5.0) < 1e-4


def test_overlapping_cameras_fuse_global_id_and_deduplicate() -> None:
    topo = TopologyConfig(
        links=[
            CameraLinkConfig(source_camera_id=101, target_camera_id=102, link_type="OVERLAPPING"),
        ],
        homographies=[
            CameraHomographyConfig(
                camera_id=101,
                zone_group="lobby",
                image_points=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                floor_points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
            ),
            CameraHomographyConfig(
                camera_id=102,
                zone_group="lobby",
                image_points=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                floor_points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
            ),
        ],
        overlap_floor_dist_thresh=1.5,
    )
    registry = GlobalTrackerRegistry(topo)
    emb = _unit_vec(7)

    p101 = [TrackedPerson(tracking_id=12, bbox=(450, 300, 550, 500), confidence=0.9, foot_point_norm=(0.5, 0.5))]
    p102 = [TrackedPerson(tracking_id=47, bbox=(460, 300, 560, 500), confidence=0.9, foot_point_norm=(0.51, 0.5))]

    registry.assign_global_ids(101, p101, {12: emb}, (1000, 1000), now_mono=10.0)
    registry.assign_global_ids(102, p102, {47: emb}, (1000, 1000), now_mono=10.1)

    assert p101[0].global_track_id == p102[0].global_track_id
    assert registry.get_deduplicated_active_count([101, 102]) == 1


def test_handoff_merges_within_window_and_splits_outside_window() -> None:
    topo = TopologyConfig(
        links=[
            CameraLinkConfig(
                source_camera_id=101,
                target_camera_id=102,
                link_type="HANDOFF",
                min_travel_sec=2.0,
                max_travel_sec=15.0,
                bidirectional=False,
            )
        ],
        reid_sim_thresh=0.72,
    )
    registry = GlobalTrackerRegistry(topo)
    emb = _unit_vec(99)

    # Person appears on Cam 101 at t=10.0, then leaves Cam 101 at t=12.0
    p1 = [TrackedPerson(tracking_id=12, bbox=(100, 100, 200, 300), confidence=0.9, foot_point_norm=(0.15, 0.3))]
    registry.assign_global_ids(101, p1, {12: emb}, (1000, 1000), now_mono=10.0)
    gid_cam101 = p1[0].global_track_id
    registry.assign_global_ids(101, [], {}, (1000, 1000), now_mono=12.0)

    # Appears on Cam 102 at t=16.0 (dt=6.0s from last_seen=10.0 -> inside [2, 15])
    p2 = [TrackedPerson(tracking_id=47, bbox=(100, 100, 200, 300), confidence=0.9, foot_point_norm=(0.15, 0.3))]
    registry.assign_global_ids(102, p2, {47: emb}, (1000, 1000), now_mono=16.0)
    assert p2[0].global_track_id == gid_cam101

    # Another person with same embedding appears at t=50.0 (outside [2, 15] and TTL=30s) -> new Global ID
    p3 = [TrackedPerson(tracking_id=88, bbox=(100, 100, 200, 300), confidence=0.9, foot_point_norm=(0.15, 0.3))]
    registry.assign_global_ids(102, p3, {88: emb}, (1000, 1000), now_mono=50.0)
    assert p3[0].global_track_id != gid_cam101


def test_same_camera_never_assigns_duplicate_global_id() -> None:
    topo = TopologyConfig(
        links=[CameraLinkConfig(source_camera_id=101, target_camera_id=102, link_type="OVERLAPPING")],
        reid_sim_thresh=0.60,
    )
    registry = GlobalTrackerRegistry(topo)
    emb = _unit_vec(12)

    p102 = [TrackedPerson(tracking_id=1, bbox=(100, 100, 200, 300), confidence=0.9, foot_point_norm=(0.15, 0.3))]
    registry.assign_global_ids(102, p102, {1: emb}, (1000, 1000), now_mono=1.0)

    # Two different local tracks on Cam 101 both wearing similar white shirts -> must get DIFFERENT global IDs
    p101 = [
        TrackedPerson(tracking_id=10, bbox=(100, 100, 200, 300), confidence=0.9, foot_point_norm=(0.15, 0.3)),
        TrackedPerson(tracking_id=11, bbox=(300, 100, 400, 300), confidence=0.9, foot_point_norm=(0.35, 0.3)),
    ]
    registry.assign_global_ids(101, p101, {10: emb, 11: emb}, (1000, 1000), now_mono=1.1)
    assert p101[0].global_track_id != p101[1].global_track_id
