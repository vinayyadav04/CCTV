"""Storage factory supporting built-in SQLite WAL and optional PostgreSQL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_service.storage.sqlite_store import SqliteOccupancyStore


def create_occupancy_store(db_url_or_path: str | Path) -> Any:
    """Return a storage backend for ``sqlite:///...`` / file path or ``postgresql://...``."""
    raw = str(db_url_or_path).strip()
    if raw.lower().startswith(("postgresql://", "postgres://")):
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL URL configured, but 'psycopg' is not installed. "
                "Install it with: pip install 'psycopg[binary]'"
            ) from exc
        return PostgresOccupancyStore(raw, psycopg)

    if raw.lower().startswith("sqlite:///"):
        raw = raw[len("sqlite:///"):]
    return SqliteOccupancyStore(Path(raw))


class PostgresOccupancyStore:  # pragma: no cover - requires live Postgres
    """Lightweight PostgreSQL adapter matching SqliteOccupancyStore's write interface."""

    def __init__(self, dsn: str, psycopg_mod: Any) -> None:
        self._dsn = dsn
        self._psycopg = psycopg_mod
        self._conn = psycopg_mod.connect(dsn, autocommit=False)
        with self._conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS CountingEvent (
                    EventId TEXT PRIMARY KEY,
                    CameraId INTEGER NOT NULL,
                    FloorId INTEGER NOT NULL,
                    ZoneId INTEGER NOT NULL,
                    TrackingId INTEGER NOT NULL,
                    GlobalTrackId INTEGER,
                    EventType TEXT NOT NULL,
                    EventTimestamp TIMESTAMPTZ NOT NULL,
                    CreatedAt TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
        self._conn.commit()

    def enqueue_events(self, events: list[Any]) -> None:
        self.record_events(events)

    def record_events(self, events: list[Any]) -> int:
        if not events:
            return 0
        with self._conn.cursor() as cur:
            for ev in events:
                cur.execute(
                    """
                    INSERT INTO CountingEvent
                        (EventId, CameraId, FloorId, ZoneId, TrackingId, GlobalTrackId, EventType, EventTimestamp)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (EventId) DO NOTHING
                    """,
                    (
                        ev.event_id,
                        ev.camera_id,
                        ev.floor_id,
                        ev.zone_id,
                        ev.tracking_id,
                        ev.global_track_id,
                        ev.event_type,
                        ev.timestamp,
                    ),
                )
        self._conn.commit()
        return len(events)

    def close(self) -> None:
        self._conn.close()
