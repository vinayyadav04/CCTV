"""Tests for 100+ Camera Scaling Phases S1-S4."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import yaml

from ml_service.api.server import create_app
from ml_service.config.models import CameraConfig, CountingEvent
from ml_service.pipeline.manager import StreamManager
from ml_service.pipeline.worker_pool import partition_cameras, write_shard_configs
from ml_service.storage.db_factory import create_occupancy_store
from ml_service.storage.sqlite_store import SqliteOccupancyStore


def test_s1_on_demand_jpeg_skips_unviewed_frames(tmp_path: Path) -> None:
    mgr = StreamManager(enable_detect=False, db_path=tmp_path / "s1.db")
    cfg = CameraConfig(camera_id=101, mall_id=1, floor_id=1, camera_name="Cam 101", rtsp_url="browser:101")
    mgr.add_or_update_camera(cfg, persist=False)
    try:
        managed = mgr._cameras[101]
        # Simulate that an initial snapshot was already captured and nobody is viewing
        managed.latest_raw_jpeg = b"initial"
        managed.latest_jpeg = b"initial-ann"
        managed.last_viewer_at = 0.0

        import cv2
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", frame)
        assert ok
        assert mgr.push_external_frame(101, buf.tobytes())
        # Give worker thread a moment to process without viewer
        import time
        time.sleep(0.15)
        assert managed.latest_raw_jpeg == b"initial"

        # Now a viewer requests snapshot -> last_viewer_at is updated
        snap = mgr.get_snapshot_jpeg(101, raw=True)
        assert snap == b"initial"
        assert managed.last_viewer_at > 0.0
    finally:
        mgr.stop_all()


def test_s2_multiplexed_ws_grid_streams_binary_frames(tmp_path: Path) -> None:
    mgr = StreamManager(enable_detect=False, db_path=tmp_path / "s2.db")
    cfg = CameraConfig(camera_id=101, mall_id=1, floor_id=1, camera_name="Cam 101", rtsp_url="browser:101")

    with TestClient(create_app(mgr)) as client:
        mgr.add_or_update_camera(cfg, persist=False)
        mgr._cameras[101].latest_grid_jpeg = b"FAKEJPEG"

        with client.websocket_connect("/ws/grid") as ws:
            ws.send_json({"subscribe": [101], "fps": 10})
            payload = ws.receive_bytes()
            cam_id = int.from_bytes(payload[:4], "big")
            assert cam_id == 101
            assert payload[4:] == b"FAKEJPEG"


def test_s3_partition_cameras_and_write_shards(tmp_path: Path) -> None:
    cams = [{"camera_id": i, "camera_name": f"Cam {i}"} for i in range(1, 11)]
    buckets = partition_cameras(cams, num_shards=4)
    assert len(buckets) == 4
    assert sum(len(b) for b in buckets) == 10

    master = tmp_path / "cameras.yaml"
    master.write_text(yaml.safe_dump({"cameras": cams, "topology": {"links": []}}), encoding="utf-8")
    shard_paths = write_shard_configs(master, num_shards=4, out_dir=tmp_path / "shards")
    assert len(shard_paths) == 4
    assert all(p.exists() for p in shard_paths)


def test_s4_batched_sqlite_enqueue_and_db_factory(tmp_path: Path) -> None:
    db_file = tmp_path / "batch.db"
    store = create_occupancy_store(f"sqlite:///{db_file}")
    assert isinstance(store, SqliteOccupancyStore)
    try:
        ev = CountingEvent(
            event_id="batch-1",
            mall_id=1,
            floor_id=1,
            camera_id=101,
            zone_id=1,
            tracking_id=7,
            global_track_id=42,
            event_type="ENTRY",
            timestamp=datetime.now(timezone.utc),
        )
        store.enqueue_events([ev])
        assert store.flush_events() == 1
        rows = store.get_recent_events(limit=5)
        assert len(rows) == 1
        assert rows[0]["GlobalTrackId"] == 42
    finally:
        store.close()
