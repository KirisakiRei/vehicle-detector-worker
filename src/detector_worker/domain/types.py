"""Shared domain models and enums for vehicle detection and crossing events."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


class GateType(StrEnum):
    FOUR_WHEELER = "four_wheeler"
    MOTORCYCLE = "motorcycle"
    MIXED = "mixed"


class VehicleType(StrEnum):
    FOUR_WHEELER = "four_wheeler"
    MOTORCYCLE = "motorcycle"


class Direction(StrEnum):
    IN = "in"
    OUT = "out"


class CameraStatus(StrEnum):
    ONLINE = "online"
    RECONNECTING = "reconnecting"
    OFFLINE = "offline"
    DEGRADED = "degraded"


class InDirection(StrEnum):
    ENTRY_TO_EXIT = "entry_to_exit"
    EXIT_TO_ENTRY = "exit_to_entry"


class DirectionMode(StrEnum):
    IN = "in"
    OUT = "out"
    BOTH = "both"


@dataclass(frozen=True, slots=True)
class NormalizedPoint:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def bottom_center_normalized(self, frame_width: int, frame_height: int) -> NormalizedPoint:
        return self.lower_center_normalized(frame_width, frame_height, vertical_ratio=1.0)

    def lower_center_normalized(
        self,
        frame_width: int,
        frame_height: int,
        *,
        vertical_ratio: float = 0.88,
    ) -> NormalizedPoint:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive")
        cx = ((self.x1 + self.x2) * 0.5) / frame_width
        cy = (self.y1 + (self.y2 - self.y1) * vertical_ratio) / frame_height
        return NormalizedPoint(
            x=min(1.0, max(0.0, cx)),
            y=min(1.0, max(0.0, cy)),
        )


@dataclass(frozen=True, slots=True)
class Detection:
    bbox: BoundingBox
    vehicle_type: VehicleType
    confidence: float


@dataclass(frozen=True, slots=True)
class TrackedObject:
    track_id: int
    bbox: BoundingBox
    vehicle_type: VehicleType
    confidence: float
    anchor: NormalizedPoint


@dataclass(frozen=True, slots=True)
class CrossingEvent:
    event_id: str
    site_id: str
    camera_id: str
    gate_type: GateType
    vehicle_type: VehicleType
    direction: Direction
    track_id: int
    confidence: float
    crossed_at: str
    snapshot_path: str | None = None
    lane_code: str | None = None
    lane_label: str | None = None
    video_timestamp_seconds: float | None = None

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "event_id": self.event_id,
            "site_id": self.site_id,
            "camera_id": self.camera_id,
            "gate_type": self.gate_type.value,
            "vehicle_type": self.vehicle_type.value,
            "direction": self.direction.value,
            "track_id": self.track_id,
            "confidence": round(self.confidence, 4),
            "crossed_at": self.crossed_at,
            "snapshot_path": self.snapshot_path,
        }
        if self.lane_code is not None:
            payload["lane_code"] = self.lane_code
        if self.lane_label is not None:
            payload["lane_label"] = self.lane_label
        if self.video_timestamp_seconds is not None:
            payload["video_timestamp_seconds"] = round(self.video_timestamp_seconds, 2)
        return payload


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    source_path: str
    width: int
    height: int
    source_fps: float
    total_frames: int


@dataclass(frozen=True, slots=True)
class FramePacket:
    camera_id: str
    frame_index: int
    timestamp_monotonic: float
    captured_at_utc: datetime
    frame: npt.NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class CountingSummary:
    camera_id: str
    frames_processed: int
    count_in: int
    count_out: int
    counts_by_vehicle_type: dict[str, dict[str, int]]
    events: tuple[CrossingEvent, ...]
    counts_by_lane: dict[str, int] = field(default_factory=dict)
