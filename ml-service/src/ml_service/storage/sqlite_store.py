"""Built-in SQLite persistence aligned with the Mall Occupancy SDD schema."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from ml_service.config.models import CountingEvent


class SqliteOccupancyStore:
    """Thread-safe SQLite store for CountingEvent, FloorOccupancy, OccupancyHistory, CameraHealth."""

    def __init__(self, db_path: Path, batch_flush_sec: float = 0.2, batch_size: int = 50) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._batch_flush_sec = batch_flush_sec
        self._batch_size = batch_size
        self._pending: deque[CountingEvent] = deque()
        self._batch_lock = threading.Lock()
        self._batch_stop = threading.Event()
        self._batch_thread = threading.Thread(
            target=self._batch_loop,
            name="sqlite-batch-flusher",
            daemon=True,
        )
        self._batch_thread.start()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def enqueue_events(self, events: list[CountingEvent]) -> None:
        """Queue counting events for asynchronous batched flush."""
        if not events:
            return
        should_flush = False
        with self._batch_lock:
            self._pending.extend(events)
            should_flush = len(self._pending) >= self._batch_size
        if should_flush:
            self.flush_events()

    def flush_events(self) -> int:
        """Flush any queued events to SQLite immediately."""
        batch: list[CountingEvent] = []
        with self._batch_lock:
            while self._pending:
                batch.append(self._pending.popleft())
        if not batch:
            return 0
        return self.record_events(batch)

    def _batch_loop(self) -> None:
        while not self._batch_stop.wait(self._batch_flush_sec):
            self.flush_events()

    def close(self) -> None:
        self._batch_stop.set()
        if self._batch_thread.is_alive():
            self._batch_thread.join(timeout=2.0)
        self.flush_events()
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS CountingEvent (
                    EventId TEXT PRIMARY KEY,
                    CameraId INTEGER NOT NULL,
                    FloorId INTEGER NOT NULL,
                    ZoneId INTEGER NOT NULL,
                    TrackingId INTEGER NOT NULL,
                    GlobalTrackId INTEGER,
                    EventType TEXT NOT NULL,
                    EventTimestamp TEXT NOT NULL,
                    CreatedAt TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_event_floor_ts ON CountingEvent (FloorId, EventTimestamp);
                CREATE INDEX IF NOT EXISTS idx_event_cam_ts ON CountingEvent (CameraId, EventTimestamp);

                CREATE TABLE IF NOT EXISTS FloorOccupancy (
                    FloorId INTEGER PRIMARY KEY,
                    CurrentOccupancy INTEGER NOT NULL DEFAULT 0,
                    LastUpdated TEXT NOT NULL,
                    Version INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS OccupancyHistory (
                    HistoryId INTEGER PRIMARY KEY AUTOINCREMENT,
                    FloorId INTEGER NOT NULL,
                    OccupancyCount INTEGER NOT NULL,
                    RecordedAt TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_history_floor_ts ON OccupancyHistory (FloorId, RecordedAt);

                CREATE TABLE IF NOT EXISTS CameraHealth (
                    CameraId INTEGER PRIMARY KEY,
                    ConnectionStatus TEXT NOT NULL,
                    LastFrameReceived TEXT,
                    LastSuccessfulInference TEXT,
                    DroppedFrames INTEGER NOT NULL DEFAULT 0,
                    LastUpdated TEXT NOT NULL
                );
                """
            )
            cols = {r[1] for r in cur.execute("PRAGMA table_info(CountingEvent)").fetchall()}
            if "GlobalTrackId" not in cols:
                cur.execute("ALTER TABLE CountingEvent ADD COLUMN GlobalTrackId INTEGER")
            self._conn.commit()

    def record_events(self, events: list[CountingEvent]) -> int:
        """Persist counting events idempotently and update FloorOccupancy. Returns newly inserted count."""
        if not events:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with self._lock:
            cur = self._conn.cursor()
            for ev in events:
                ts_iso = ev.timestamp.isoformat()
                cur.execute(
                    """
                    INSERT OR IGNORE INTO CountingEvent
                        (EventId, CameraId, FloorId, ZoneId, TrackingId, GlobalTrackId, EventType, EventTimestamp, CreatedAt)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        ev.camera_id,
                        ev.floor_id,
                        ev.zone_id,
                        ev.tracking_id,
                        ev.global_track_id,
                        ev.event_type,
                        ts_iso,
                        now_iso,
                    ),
                )
                if cur.rowcount == 0:
                    continue
                inserted += 1
                delta = 1 if ev.event_type in ("ENTRY", "TRANSFER_IN") else -1
                cur.execute(
                    """
                    INSERT INTO FloorOccupancy (FloorId, CurrentOccupancy, LastUpdated, Version)
                    VALUES (?, MAX(0, ?), ?, 1)
                    ON CONFLICT(FloorId) DO UPDATE SET
                        CurrentOccupancy = MAX(0, CurrentOccupancy + ?),
                        LastUpdated = excluded.LastUpdated,
                        Version = Version + 1
                    """,
                    (ev.floor_id, delta, now_iso, delta),
                )
            self._conn.commit()
        return inserted

    def record_history_snapshot(self, floor_occupancies: dict[int, int]) -> None:
        if not floor_occupancies:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            cur = self._conn.cursor()
            for fid, occ in floor_occupancies.items():
                cur.execute(
                    "INSERT INTO OccupancyHistory (FloorId, OccupancyCount, RecordedAt) VALUES (?, ?, ?)",
                    (fid, max(0, int(occ)), now_iso),
                )
            self._conn.commit()

    def upsert_camera_health(
        self,
        camera_id: int,
        status: str,
        last_frame: datetime | None,
        dropped_frames: int,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        lf_iso = last_frame.isoformat() if last_frame else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO CameraHealth
                    (CameraId, ConnectionStatus, LastFrameReceived, LastSuccessfulInference, DroppedFrames, LastUpdated)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(CameraId) DO UPDATE SET
                    ConnectionStatus = excluded.ConnectionStatus,
                    LastFrameReceived = excluded.LastFrameReceived,
                    LastSuccessfulInference = excluded.LastSuccessfulInference,
                    DroppedFrames = excluded.DroppedFrames,
                    LastUpdated = excluded.LastUpdated
                """,
                (camera_id, status, lf_iso, now_iso if status == "ONLINE" else None, dropped_frames, now_iso),
            )
            self._conn.commit()

    def get_recent_events(
        self,
        limit: int = 100,
        floor_id: int | None = None,
        camera_id: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if floor_id is not None:
            clauses.append("FloorId = ?")
            params.append(floor_id)
        if camera_id is not None:
            clauses.append("CameraId = ?")
            params.append(camera_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(500, limit)))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT EventId, CameraId, FloorId, ZoneId, TrackingId, GlobalTrackId, EventType, EventTimestamp, CreatedAt
                FROM CountingEvent
                {where}
                ORDER BY EventTimestamp DESC, CreatedAt DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_occupancy_history(
        self,
        floor_id: int | None = None,
        limit: int = 120,
    ) -> list[dict[str, Any]]:
        where = "WHERE FloorId = ?" if floor_id is not None else ""
        params: list[Any] = [floor_id] if floor_id is not None else []
        params.append(max(1, min(1000, limit)))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT HistoryId, FloorId, OccupancyCount, RecordedAt
                FROM OccupancyHistory
                {where}
                ORDER BY RecordedAt DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_footfall_report(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    ce.FloorId,
                    SUM(CASE WHEN ce.EventType IN ('ENTRY', 'TRANSFER_IN') THEN 1 ELSE 0 END) AS TotalIn,
                    SUM(CASE WHEN ce.EventType IN ('EXIT', 'TRANSFER_OUT') THEN 1 ELSE 0 END) AS TotalOut,
                    COALESCE(fo.CurrentOccupancy, MAX(0, SUM(CASE WHEN ce.EventType IN ('ENTRY', 'TRANSFER_IN') THEN 1 ELSE -1 END))) AS NetOccupancy,
                    COUNT(*) AS TotalEvents
                FROM CountingEvent ce
                LEFT JOIN FloorOccupancy fo ON fo.FloorId = ce.FloorId
                GROUP BY ce.FloorId
                ORDER BY ce.FloorId
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_db_stats(self) -> dict[str, Any]:
        with self._lock:
            ev_count = self._conn.execute("SELECT COUNT(*) FROM CountingEvent").fetchone()[0]
            hist_count = self._conn.execute("SELECT COUNT(*) FROM OccupancyHistory").fetchone()[0]
            health_count = self._conn.execute("SELECT COUNT(*) FROM CameraHealth").fetchone()[0]
        return {
            "db_path": str(self._db_path.resolve()),
            "counting_events": ev_count,
            "occupancy_history": hist_count,
            "camera_health_rows": health_count,
        }
