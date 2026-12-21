"""Pydantic schemas and YAML loader for per-camera detection configuration."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from detector_worker.domain.errors import ConfigurationError
from detector_worker.domain.types import (
    Direction,
    DirectionMode,
    GateType,
    InDirection,
    NormalizedPoint,
)

_MIN_SEGMENT_LENGTH_SQ = 1e-6


class NormalizedPointSchema(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)

    def to_domain(self) -> NormalizedPoint:
        return NormalizedPoint(x=self.x, y=self.y)


class CountingBranchSchema(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    color: str = Field(default="#10b981", max_length=32)
    line: tuple[NormalizedPointSchema, NormalizedPointSchema]

    @field_validator("line")
    @classmethod
    def validate_non_degenerate_branch(
        cls,
        line: tuple[NormalizedPointSchema, NormalizedPointSchema],
    ) -> tuple[NormalizedPointSchema, NormalizedPointSchema]:
        start, end = line
        dx = end.x - start.x
        dy = end.y - start.y
        if (dx * dx + dy * dy) < _MIN_SEGMENT_LENGTH_SQ:
            raise ValueError("branch virtual line endpoints must not coincide")
        return line

    def segment(self) -> tuple[NormalizedPoint, NormalizedPoint]:
        return (self.line[0].to_domain(), self.line[1].to_domain())


class CountingLaneSchema(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    direction: Direction = Direction.IN
    color: str = Field(default="#10b981", max_length=32)
    entry_line: tuple[NormalizedPointSchema, NormalizedPointSchema]
    exit_line: tuple[NormalizedPointSchema, NormalizedPointSchema]

    @field_validator("entry_line", "exit_line")
    @classmethod
    def validate_non_degenerate_lane_line(
        cls,
        line: tuple[NormalizedPointSchema, NormalizedPointSchema],
    ) -> tuple[NormalizedPointSchema, NormalizedPointSchema]:
        start, end = line
        dx = end.x - start.x
        dy = end.y - start.y
        if (dx * dx + dy * dy) < _MIN_SEGMENT_LENGTH_SQ:
            raise ValueError("lane virtual line endpoints must not coincide")
        return line

    def entry_segment(self) -> tuple[NormalizedPoint, NormalizedPoint]:
        return (self.entry_line[0].to_domain(), self.entry_line[1].to_domain())

    def exit_segment(self) -> tuple[NormalizedPoint, NormalizedPoint]:
        return (self.exit_line[0].to_domain(), self.exit_line[1].to_domain())


class CountingZoneSchema(BaseModel):
    entry_line: tuple[NormalizedPointSchema, NormalizedPointSchema]
    exit_line: tuple[NormalizedPointSchema, NormalizedPointSchema]
    in_direction: InDirection = InDirection.ENTRY_TO_EXIT
    direction_mode: DirectionMode = DirectionMode.BOTH
    show_lines_overlay: bool = True
    branches: list[CountingBranchSchema] = Field(default_factory=list)
    lanes: list[CountingLaneSchema] = Field(default_factory=list, max_length=6)

    @field_validator("entry_line", "exit_line")
    @classmethod
    def validate_non_degenerate_line(
        cls,
        line: tuple[NormalizedPointSchema, NormalizedPointSchema],
    ) -> tuple[NormalizedPointSchema, NormalizedPointSchema]:
        start, end = line
        dx = end.x - start.x
        dy = end.y - start.y
        if (dx * dx + dy * dy) < _MIN_SEGMENT_LENGTH_SQ:
            raise ValueError("virtual line endpoints must not coincide")
        return line

    @model_validator(mode="after")
    def validate_unique_branch_ids(self) -> CountingZoneSchema:
        seen: set[str] = set()
        for branch in self.branches:
            if branch.id in seen:
                raise ValueError(f"duplicate branch id in counting_zone: {branch.id}")
            seen.add(branch.id)
        seen_lanes: set[str] = set()
        for lane in self.lanes:
            if lane.id in seen_lanes:
                raise ValueError(f"duplicate lane id in counting_zone: {lane.id}")
            seen_lanes.add(lane.id)
        return self

    def entry_segment(self) -> tuple[NormalizedPoint, NormalizedPoint]:
        return (self.entry_line[0].to_domain(), self.entry_line[1].to_domain())

    def exit_segment(self) -> tuple[NormalizedPoint, NormalizedPoint]:
        return (self.exit_line[0].to_domain(), self.exit_line[1].to_domain())


class CameraConfig(BaseModel):
    camera_id: str = Field(min_length=1)
    site_id: str = Field(min_length=1)
    config_version: int = Field(default=1, ge=1)
    gate_type: GateType
    assigned_worker: str = Field(default="")
    rtsp_url: str | None = Field(default=None)
    target_fps: float = Field(default=12.0, gt=0.0, le=60.0)
    confidence_threshold: float = Field(default=0.35, gt=0.0, lt=1.0)
    min_track_frames: int = Field(default=4, ge=1, le=60)
    track_buffer_seconds: float = Field(default=6.0, ge=1.0, le=30.0)
    count_ttl_seconds: float = Field(default=180.0, ge=5.0, le=3600.0)
    roi_polygon: list[NormalizedPointSchema] = Field(default_factory=list)
    counting_zone: CountingZoneSchema

    @field_validator("roi_polygon")
    @classmethod
    def validate_roi_polygon(
        cls,
        points: list[NormalizedPointSchema],
    ) -> list[NormalizedPointSchema]:
        if len(points) in (1, 2):
            raise ValueError("roi_polygon must be empty or contain at least 3 points")
        return points

    def roi_points(self) -> tuple[NormalizedPoint, ...]:
        return tuple(point.to_domain() for point in self.roi_polygon)


class CamerasFileConfig(BaseModel):
    cameras: list[CameraConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_camera_ids(self) -> CamerasFileConfig:
        seen: set[str] = set()
        for camera in self.cameras:
            if camera.camera_id in seen:
                raise ValueError(f"duplicate camera_id in configuration: {camera.camera_id}")
            seen.add(camera.camera_id)
        return self

    def get_camera(self, camera_id: str) -> CameraConfig:
        for camera in self.cameras:
            if camera.camera_id == camera_id:
                return camera
        raise ConfigurationError(f"camera_id not found in configuration: {camera_id}")


def load_cameras_config(path: Path) -> CamerasFileConfig:
    if not path.exists():
        raise ConfigurationError(f"configuration file does not exist: {path}")
    try:
        raw_content = path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_content)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"failed to read configuration file {path}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigurationError(f"configuration file must contain a YAML mapping: {path}")

    try:
        return CamerasFileConfig.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigurationError(f"invalid camera configuration in {path}: {exc}") from exc
