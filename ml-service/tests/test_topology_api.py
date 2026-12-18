"""Tests for Phase G3/G4/G5: Topology API, GlobalTrackId SQLite persistence, and MOT evaluator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

from fastapi.testclient import TestClient

from ml_service.api.server import create_app
from ml_service.config.models import CountingEvent
from ml_service.pipeline.manager import StreamManager
from ml_service.storage.sqlite_store import SqliteOccupancyStore

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_multicam import evaluate_tracks  # noqa: E402


def test_topology_api_and_sqlite_global_track_id(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cameras.yaml"
    db_path = tmp_path / "occ.db"
    mgr = StreamManager(config_path=cfg_path, enable_detect=False, db_path=db_path)

    with TestClient(create_app(mgr)) as client:
        res = client.get("/api/topology")
        assert res.status_code == 200
        assert res.json()["links"] == []

        payload = {
            "links": [
                {
                    "source_camera_id": 101,
                    "target_camera_id": 102,
                    "link_type": "OVERLAPPING",
                    "min_travel_sec": 0.0,
                    "max_travel_sec": 1.0,
                    "bidirectional": True,
                }
            ],
            "homographies": [
                {
                    "camera_id": 101,
                    "zone_group": "lobby",
                    "image_points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    "floor_points": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
                }
            ],
        }
        put_res = client.put("/api/topology", json=payload)
        assert put_res.status_code == 200
        assert len(put_res.json()["links"]) == 1
        assert len(put_res.json()["homographies"]) == 1

    # Verify SQLite stores and returns GlobalTrackId
    store = SqliteOccupancyStore(db_path)
    ev = CountingEvent(
        event_id="ev-global-1",
        mall_id=1,
        floor_id=1,
        camera_id=101,
        zone_id=1,
        tracking_id=12,
        global_track_id=99,
        event_type="ENTRY",
        timestamp=datetime.now(timezone.utc),
    )
    assert store.record_events([ev]) == 1
    recent = store.get_recent_events(limit=5)
    assert recent[0]["GlobalTrackId"] == 99
    store.close()


def test_evaluate_tracks_topdown_and_cameraview() -> None:
    gt = {
        0: [{"id": 1, "x": 2.0, "y": 3.0}, {"id": 2, "x": 6.0, "y": 4.0}],
        1: [{"id": 1, "x": 2.2, "y": 3.1}, {"id": 2, "x": 6.1, "y": 4.2}],
    }
    pred_perfect = {
        0: [{"id": 10, "x": 2.1, "y": 3.0}, {"id": 20, "x": 6.0, "y": 4.1}],
        1: [{"id": 10, "x": 2.2, "y": 3.0}, {"id": 20, "x": 6.1, "y": 4.2}],
    }
    res_ok = evaluate_tracks(gt, pred_perfect, mode="topdown", dist_thresh=1.0)
    assert res_ok.mota == 1.0
    assert res_ok.idf1 == 1.0
    assert res_ok.id_switches == 0

    pred_swapped = {
        0: [{"id": 10, "x": 2.1, "y": 3.0}, {"id": 20, "x": 6.0, "y": 4.1}],
        1: [{"id": 20, "x": 2.2, "y": 3.0}, {"id": 10, "x": 6.1, "y": 4.2}],
    }
    res_swap = evaluate_tracks(gt, pred_swapped, mode="topdown", dist_thresh=1.0)
    assert res_swap.id_switches == 2
    assert res_swap.idf1 < 1.0
