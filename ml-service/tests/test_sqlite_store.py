from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from ml_service.api.server import create_app
from ml_service.config.models import CountingEvent
from ml_service.pipeline.manager import StreamManager
from ml_service.storage.sqlite_store import SqliteOccupancyStore


def test_sqlite_store_idempotency_and_footfall(tmp_path: Path) -> None:
    store = SqliteOccupancyStore(tmp_path / "test.db")
    ts = datetime.now(timezone.utc)
    ev1 = CountingEvent("ev-1", 1, 2, 101, 1, 42, "ENTRY", ts)
    ev2 = CountingEvent("ev-2", 1, 2, 101, 1, 43, "EXIT", ts)

    # Insert ev1 twice -> idempotent, only 1 inserted
    assert store.record_events([ev1, ev1]) == 1
    assert store.record_events([ev2]) == 1

    store.record_history_snapshot({2: 0})
    store.upsert_camera_health(101, "ONLINE", ts, 0)

    stats = store.get_db_stats()
    assert stats["counting_events"] == 2
    assert stats["occupancy_history"] == 1
    assert stats["camera_health_rows"] == 1

    ff = store.get_footfall_report()
    assert len(ff) == 1
    assert ff[0]["FloorId"] == 2
    assert ff[0]["TotalIn"] == 1
    assert ff[0]["TotalOut"] == 1
    store.close()


def test_history_api_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api_test.db"
    mgr = StreamManager(config_path=tmp_path / "cams.yaml", enable_detect=False, db_path=db_path)
    app = create_app(mgr)

    with TestClient(app) as client:
        assert mgr.store is not None
        mgr.store.record_events(
            [CountingEvent("e-100", 1, 1, 101, 1, 7, "ENTRY", datetime.now(timezone.utc))]
        )
        db_res = client.get("/api/health/db").json()
        assert db_res["enabled"] is True
        assert db_res["counting_events"] == 1

        ev_res = client.get("/api/events").json()
        assert len(ev_res["events"]) == 1
        assert ev_res["events"][0]["EventType"] == "ENTRY"

        ff_res = client.get("/api/reports/footfall").json()
        assert ff_res["floors"][0]["TotalIn"] == 1
