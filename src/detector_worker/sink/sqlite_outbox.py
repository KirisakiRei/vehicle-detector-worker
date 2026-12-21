"""Crash-safe SQLite outbox queue guaranteeing at-least-once event delivery."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from detector_worker.domain.types import CrossingEvent


@dataclass(frozen=True, slots=True)
class OutboxRecord:
    event_id: str
    payload_json: str
    retry_count: int
    created_at: str


class SqliteEventOutbox:
    """Persistent local FIFO outbox backed by SQLite in WAL mode."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS event_outbox (
                event_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                retry_count INTEGER NOT NULL DEFAULT 0,
                last_error TEXT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def enqueue(self, event: CrossingEvent) -> bool:
        payload_json = json.dumps(event.to_payload(), separators=(",", ":"))
        created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO event_outbox (event_id, payload_json, created_at)
                VALUES (?, ?, ?)
                """,
                (event.event_id, payload_json, created_at),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def fetch_pending(self, limit: int = 50) -> list[OutboxRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, payload_json, retry_count, created_at
                FROM event_outbox
                ORDER BY created_at ASC, rowid ASC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()

        return [
            OutboxRecord(
                event_id=str(row[0]),
                payload_json=str(row[1]),
                retry_count=int(row[2]),
                created_at=str(row[3]),
            )
            for row in rows
        ]

    def mark_delivered(self, event_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM event_outbox WHERE event_id = ?", (event_id,))
            self._conn.commit()

    def record_attempt_failure(self, event_id: str, error_message: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE event_outbox
                SET retry_count = retry_count + 1, last_error = ?
                WHERE event_id = ?
                """,
                (error_message[:500], event_id),
            )
            self._conn.commit()

    def pending_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(1) FROM event_outbox").fetchone()
            return int(row[0]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
