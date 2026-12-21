"""Event sink protocol shared by offline and HTTP/outbox publishers."""

from __future__ import annotations

from typing import Protocol

from detector_worker.domain.types import CrossingEvent


class EventSink(Protocol):
    def publish(self, event: CrossingEvent) -> None: ...

    def flush(self, timeout_seconds: float = 10.0) -> int: ...

    def close(self) -> None: ...
