"""Unit tests for multi-branch counting (Visitor vs Ojol), cropped snapshots, and video trimming."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from detector_worker.capture.video_reader import DeterministicVideoReader
from detector_worker.config.camera_schema import (
    CameraConfig,
    CountingBranchSchema,
    CountingLaneSchema,
    CountingZoneSchema,
    NormalizedPointSchema,
)
from detector_worker.counter.line_counter import DoubleLineCounter
from detector_worker.domain.types import (
    BoundingBox,
    Direction,
    DirectionMode,
    GateType,
    InDirection,
    NormalizedPoint,
    TrackedObject,
    VehicleType,
)
from detector_worker.sink.snapshot_writer import save_vehicle_snapshot


def _branch_camera() -> CameraConfig:
    return CameraConfig(
        camera_id="cam-motor-north",
        site_id="site-mall",
        gate_type=GateType.MOTORCYCLE,
        min_track_frames=3,
        counting_zone=CountingZoneSchema(
            entry_line=(
                NormalizedPointSchema(x=0.15, y=0.25),
                NormalizedPointSchema(x=0.40, y=0.25),
            ),
            exit_line=(
                NormalizedPointSchema(x=0.20, y=0.75),
                NormalizedPointSchema(x=0.80, y=0.75),
            ),
            in_direction=InDirection.ENTRY_TO_EXIT,
            direction_mode=DirectionMode.IN,
            branches=[
                CountingBranchSchema(
                    id="visitor",
                    label="Visitor",
                    color="#10b981",
                    line=(
                        NormalizedPointSchema(x=0.20, y=0.75),
                        NormalizedPointSchema(x=0.80, y=0.75),
                    ),
                ),
                CountingBranchSchema(
                    id="ojol",
                    label="Ojol",
                    color="#38bdf8",
                    line=(
                        NormalizedPointSchema(x=0.50, y=0.28),
                        NormalizedPointSchema(x=0.75, y=0.45),
                    ),
                ),
            ],
        ),
    )


def _moto(track_id: int, x: float, y: float) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        bbox=BoundingBox(x1=100, y1=100, x2=180, y2=220),
        vehicle_type=VehicleType.MOTORCYCLE,
        confidence=0.91,
        anchor=NormalizedPoint(x=x, y=y),
    )


def test_multi_branch_separates_visitor_and_ojol_and_blocks_parked_and_double_count() -> None:
    counter = DoubleLineCounter(_branch_camera())
    t0 = datetime(2026, 12, 12, 7, 5, 0, tzinfo=UTC)

    # Track 1: IN 1 -> Visitor branch (IN 2)
    visitor_path = [(0.25, 0.15), (0.28, 0.35), (0.38, 0.65), (0.45, 0.85)]
    # Track 2: IN 1 -> Ojol branch (then keeps moving across IN 2 -> must NOT double-count!)
    ojol_path = [(0.26, 0.15), (0.30, 0.32), (0.55, 0.35), (0.68, 0.30), (0.60, 0.85)]
    # Track 3: Parked/moving on right side crossing Ojol without crossing IN 1 -> ignored!
    parked_path = [(0.70, 0.25), (0.62, 0.36), (0.55, 0.48), (0.50, 0.85)]

    collected = []
    for step in range(5):
        objs = []
        if step < len(visitor_path):
            objs.append(_moto(1, *visitor_path[step]))
        if step < len(ojol_path):
            objs.append(_moto(2, *ojol_path[step]))
        if step < len(parked_path):
            objs.append(_moto(3, *parked_path[step]))
        collected.extend(counter.update(objs, now_monotonic=step * 0.2, captured_at_utc=t0))

    assert len(collected) == 2
    by_track = {ev.track_id: ev for ev in collected}
    assert by_track[1].lane_code == "visitor"
    assert by_track[1].lane_label == "Visitor"
    assert by_track[1].direction == Direction.IN
    assert by_track[2].lane_code == "ojol"
    assert by_track[2].lane_label == "Ojol"
    assert counter.counts_by_lane == {"visitor": 1, "ojol": 1}
    assert counter.count_in == 2
    assert counter.count_out == 0


def test_save_vehicle_snapshot_crops_with_padding_and_dated_gate_hierarchy(tmp_path: Path) -> None:
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    ts = datetime(2026, 12, 24, 14, 5, 32, tzinfo=UTC)
    rel = save_vehicle_snapshot(
        frame,
        BoundingBox(x1=200, y1=150, x2=300, y2=250),
        base_dir=tmp_path,
        gate_name="Gate Motor North",
        event_id="550e8400-e29b-41d4-a716-446655440000",
        track_id=42,
        lane_code="ojol",
        captured_at_utc=ts,
    )
    assert rel == "gate-motor-north/2026/12/24/140532_20261224_ojol_t042_550e8400.jpg"
    abs_path = tmp_path / rel
    assert abs_path.exists()
    img = cv2.imread(str(abs_path))
    assert img is not None
    # 100x100 bbox + 18% padding on both sides => ~136x136
    assert img.shape[0] == 136
    assert img.shape[1] == 136


def test_video_reader_trim_range(tmp_path: Path) -> None:
    clip_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter.fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(40):  # 4.0 seconds at 10 fps
        writer.write(np.full((120, 160, 3), i * 5, dtype=np.uint8))
    writer.release()

    reader = DeterministicVideoReader(
        clip_path,
        camera_id="cam-trim",
        target_fps=10.0,
        start_seconds=1.0,
        end_seconds=2.5,
    )
    packets = list(reader.frames())
    assert len(packets) >= 14
    assert packets[0].timestamp_monotonic >= 0.9
    assert packets[-1].timestamp_monotonic <= 2.55


def test_write_progress_survives_windows_permission_error(
    tmp_path: Path, monkeypatch
) -> None:
    from detector_worker.pipeline.video_runner import _write_progress

    progress_path = tmp_path / "progress.json"
    calls = {"count": 0}
    orig_replace = Path.replace

    def flaky_replace(self: Path, target: Path) -> Path:
        calls["count"] += 1
        if calls["count"] <= 2:
            raise PermissionError(13, "Access is denied")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)

    _write_progress(
        progress_path,
        frames_processed=50,
        total_frames=100,
        count_in=3,
        count_out=0,
        counts_by_lane={"visitor": 2, "ojol": 1},
        status="running",
    )

    assert calls["count"] == 3
    assert progress_path.exists()
    assert '"percent": 50.0' in progress_path.read_text(encoding="utf-8")


def test_multi_branch_id_switch_recovery_and_spatial_anti_double_count() -> None:
    counter = DoubleLineCounter(_branch_camera())
    t0 = datetime(2026, 12, 12, 7, 10, 0, tzinfo=UTC)

    # Track 10 spawns INSIDE the interior (simulating an ID switch after IN 1) and crosses Visitor.
    recovered_path = [
        (0.42, 0.62, BoundingBox(480, 400, 620, 560)),
        (0.43, 0.70, BoundingBox(490, 440, 630, 600)),
        (0.44, 0.78, BoundingBox(500, 480, 640, 640)),
        (0.45, 0.84, BoundingBox(510, 510, 650, 670)),
    ]
    events = []
    for step, (x, y, box) in enumerate(recovered_path):
        obj = TrackedObject(
            track_id=10,
            bbox=box,
            vehicle_type=VehicleType.MOTORCYCLE,
            confidence=0.82,
            anchor=NormalizedPoint(x=x, y=y),
        )
        events.extend(counter.update([obj], now_monotonic=step * 0.1, captured_at_utc=t0))

    assert len(events) == 1
    assert events[0].lane_code == "visitor"

    # Track 11 spawns on the EXACT same scooter footprint 0.1s later (ID switch right on the line).
    dup_path = [
        (0.43, 0.71, BoundingBox(492, 445, 632, 605)),
        (0.44, 0.77, BoundingBox(502, 482, 642, 642)),
        (0.45, 0.83, BoundingBox(512, 512, 652, 672)),
    ]
    dup_events = []
    for idx, (x, y, box) in enumerate(dup_path):
        obj = TrackedObject(
            track_id=11,
            bbox=box,
            vehicle_type=VehicleType.MOTORCYCLE,
            confidence=0.80,
            anchor=NormalizedPoint(x=x, y=y),
        )
        dup_events.extend(
            counter.update([obj], now_monotonic=0.35 + idx * 0.05, captured_at_utc=t0)
        )

    assert dup_events == []
    assert counter.count_in == 1

    # Track 12 crosses Visitor simultaneously on the right side (side-by-side) -> MUST count!
    side_path = [
        (0.72, 0.62, BoundingBox(860, 400, 1000, 560)),
        (0.72, 0.71, BoundingBox(860, 445, 1000, 605)),
        (0.72, 0.79, BoundingBox(860, 490, 1000, 650)),
        (0.72, 0.84, BoundingBox(860, 515, 1000, 675)),
    ]
    side_events = []
    for idx, (x, y, box) in enumerate(side_path):
        obj = TrackedObject(
            track_id=12,
            bbox=box,
            vehicle_type=VehicleType.MOTORCYCLE,
            confidence=0.85,
            anchor=NormalizedPoint(x=x, y=y),
        )
        side_events.extend(
            counter.update([obj], now_monotonic=0.35 + idx * 0.05, captured_at_utc=t0)
        )

    assert len(side_events) == 1
    assert counter.count_in == 2
    assert counter.counts_by_lane == {"visitor": 2, "ojol": 0}


def test_multi_lane_separate_in_out_and_reverse_rejection() -> None:
    cfg = CameraConfig(
        camera_id="cam-mixed-split",
        site_id="site-mall",
        gate_type=GateType.MIXED,
        min_track_frames=3,
        counting_zone=CountingZoneSchema(
            entry_line=(NormalizedPointSchema(x=0.1, y=0.4), NormalizedPointSchema(x=0.9, y=0.4)),
            exit_line=(NormalizedPointSchema(x=0.1, y=0.7), NormalizedPointSchema(x=0.9, y=0.7)),
            in_direction=InDirection.ENTRY_TO_EXIT,
            direction_mode=DirectionMode.BOTH,
            lanes=[
                CountingLaneSchema(
                    id="gate_in",
                    label="Gate IN",
                    direction=Direction.IN,
                    color="#10b981",
                    entry_line=(
                        NormalizedPointSchema(x=0.10, y=0.40),
                        NormalizedPointSchema(x=0.45, y=0.40),
                    ),
                    exit_line=(
                        NormalizedPointSchema(x=0.10, y=0.70),
                        NormalizedPointSchema(x=0.45, y=0.70),
                    ),
                ),
                CountingLaneSchema(
                    id="gate_out",
                    label="Gate OUT",
                    direction=Direction.OUT,
                    color="#f59e0b",
                    entry_line=(
                        NormalizedPointSchema(x=0.55, y=0.70),
                        NormalizedPointSchema(x=0.90, y=0.70),
                    ),
                    exit_line=(
                        NormalizedPointSchema(x=0.55, y=0.40),
                        NormalizedPointSchema(x=0.90, y=0.40),
                    ),
                ),
            ],
        ),
    )
    counter = DoubleLineCounter(cfg)
    t0 = datetime(2026, 12, 12, 8, 0, 0, tzinfo=UTC)

    # Track 1: enters Gate IN top -> bottom (valid IN)
    in_path = [(0.25, 0.30), (0.25, 0.50), (0.25, 0.65), (0.25, 0.80)]
    # Track 2: exits Gate OUT bottom -> top (valid OUT)
    out_path = [(0.72, 0.80), (0.72, 0.60), (0.72, 0.45), (0.72, 0.30)]
    # Track 3: goes backwards on Gate IN (bottom -> top) -> must be ignored!
    wrong_way = [(0.30, 0.82), (0.30, 0.62), (0.30, 0.48), (0.30, 0.25)]

    collected = []
    for step in range(4):
        collected.extend(
            counter.update(
                [
                    _moto(1, *in_path[step]),
                    _moto(2, *out_path[step]),
                    _moto(3, *wrong_way[step]),
                ],
                now_monotonic=step * 0.2,
                captured_at_utc=t0,
            )
        )

    assert len(collected) == 2
    by_track = {ev.track_id: ev for ev in collected}
    assert by_track[1].direction == Direction.IN
    assert by_track[1].lane_code == "gate_in"
    assert by_track[2].direction == Direction.OUT
    assert by_track[2].lane_code == "gate_out"
    assert counter.count_in == 1
    assert counter.count_out == 1
    assert counter.counts_by_lane == {"gate_in": 1, "gate_out": 1}


def test_multi_lane_merge_two_in1_to_one_shared_in2_no_double_count() -> None:
    shared_exit = (
        NormalizedPointSchema(x=0.25, y=0.72),
        NormalizedPointSchema(x=0.75, y=0.72),
    )
    cfg = CameraConfig(
        camera_id="cam-merge",
        site_id="site-mall",
        gate_type=GateType.MOTORCYCLE,
        min_track_frames=3,
        counting_zone=CountingZoneSchema(
            entry_line=(NormalizedPointSchema(x=0.1, y=0.35), NormalizedPointSchema(x=0.9, y=0.35)),
            exit_line=shared_exit,
            in_direction=InDirection.ENTRY_TO_EXIT,
            direction_mode=DirectionMode.IN,
            lanes=[
                CountingLaneSchema(
                    id="in1_left",
                    label="IN 1 Left",
                    direction=Direction.IN,
                    color="#10b981",
                    entry_line=(
                        NormalizedPointSchema(x=0.08, y=0.36),
                        NormalizedPointSchema(x=0.44, y=0.36),
                    ),
                    exit_line=shared_exit,
                ),
                CountingLaneSchema(
                    id="in1_right",
                    label="IN 1 Right",
                    direction=Direction.IN,
                    color="#a855f7",
                    entry_line=(
                        NormalizedPointSchema(x=0.56, y=0.36),
                        NormalizedPointSchema(x=0.92, y=0.36),
                    ),
                    exit_line=shared_exit,
                ),
            ],
        ),
    )
    counter = DoubleLineCounter(cfg)
    t0 = datetime(2026, 12, 12, 8, 5, 0, tzinfo=UTC)

    left_path = [(0.22, 0.25), (0.28, 0.45), (0.40, 0.65), (0.45, 0.82)]
    right_path = [(0.78, 0.25), (0.70, 0.45), (0.58, 0.65), (0.55, 0.82)]

    collected = []
    for step in range(4):
        objs = [
            TrackedObject(
                track_id=101,
                bbox=BoundingBox(100, 100, 180, 220),
                vehicle_type=VehicleType.MOTORCYCLE,
                confidence=0.9,
                anchor=NormalizedPoint(*left_path[step]),
            ),
            TrackedObject(
                track_id=102,
                bbox=BoundingBox(700, 100, 780, 220),
                vehicle_type=VehicleType.MOTORCYCLE,
                confidence=0.9,
                anchor=NormalizedPoint(*right_path[step]),
            ),
        ]
        collected.extend(counter.update(objs, now_monotonic=step * 0.2, captured_at_utc=t0))

    assert len(collected) == 2
    by_track = {ev.track_id: ev for ev in collected}
    assert by_track[101].lane_code == "in1_left"
    assert by_track[102].lane_code == "in1_right"
    assert counter.count_in == 2
    assert counter.counts_by_lane == {"in1_left": 1, "in1_right": 1}
