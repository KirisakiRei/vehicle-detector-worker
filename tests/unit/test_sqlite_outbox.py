from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from detector_worker.domain.types import CrossingEvent, Direction, GateType, VehicleType
from detector_worker.sink.sqlite_outbox import SqliteEventOutbox


def _sample_event(event_id: str | None = None) -> CrossingEvent:
    return CrossingEvent(
        event_id=event_id or str(uuid4()),
        site_id="site-mall-central",
        camera_id="cam-gate-north-r4",
        gate_type=GateType.FOUR_WHEELER,
        vehicle_type=VehicleType.FOUR_WHEELER,
        direction=Direction.IN,
        track_id=12,
        confidence=0.91,
        crossed_at="2026-11-26T08:15:30.125Z",
        snapshot_path=None,
    )


def test_outbox_enqueue_idempotent_retry_and_deliver(tmp_path: Path) -> None:
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite")
    try:
        ev = _sample_event()
        assert outbox.enqueue(ev) is True
        assert outbox.enqueue(ev) is False  # Duplicate event_id ignored idempotently.
        assert outbox.pending_count() == 1

        records = outbox.fetch_pending(limit=10)
        assert len(records) == 1
        assert records[0].event_id == ev.event_id
        assert records[0].retry_count == 0

        outbox.record_attempt_failure(ev.event_id, "connection refused")
        retried = outbox.fetch_pending(limit=10)
        assert retried[0].retry_count == 1

        outbox.mark_delivered(ev.event_id)
        assert outbox.pending_count() == 0
    finally:
        outbox.close()
