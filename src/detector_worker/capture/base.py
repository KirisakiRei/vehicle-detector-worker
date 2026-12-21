"""Capture layer protocols shared between offline MP4 and live RTSP readers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from detector_worker.domain.types import FramePacket, VideoMetadata


class FrameSource(Protocol):
    @property
    def metadata(self) -> VideoMetadata: ...

    def frames(self) -> Iterator[FramePacket]: ...

    def close(self) -> None: ...
