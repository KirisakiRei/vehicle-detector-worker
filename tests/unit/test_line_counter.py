from __future__ import annotations

from datetime import UTC, datetime

from detector_worker.config.camera_schema import (
    CameraConfig,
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


def _make_config(
    *,
    in_direction: InDirection = InDirection.ENTRY_TO_EXIT,
    direction_mode: DirectionMode = DirectionMode.BOTH,
    min_track_frames: int = 4,
    count_ttl_seconds: float = 180.0,
) -> CameraConfig:
    return CameraConfig(
        camera_id="cam-gate-north-r4",
        site_id="site-mall-central",
        gate_type=GateType.FOUR_WHEELER,
        min_track_frames=min_track_frames,
        count_ttl_seconds=count_ttl_seconds,
        counting_zone=CountingZoneSchema(
            entry_line=(
                NormalizedPointSchema(x=0.1, y=0.50),
                NormalizedPointSchema(x=0.9, y=0.50),
            ),
            exit_line=(
                NormalizedPointSchema(x=0.1, y=0.65),
                NormalizedPointSchema(x=0.9, y=0.65),
            ),
            in_direction=in_direction,
            direction_mode=direction_mode,
        ),
    )


def _make_obj(
    track_id: int,
    x: float,
    y: float,
    vehicle_type: VehicleType = VehicleType.FOUR_WHEELER,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        bbox=BoundingBox(x1=100.0, y1=100.0, x2=200.0, y2=200.0),
        vehicle_type=vehicle_type,
        confidence=0.88,
        anchor=NormalizedPoint(x=x, y=y),
    )


def test_normal_in_and_out_crossings() -> None:
    counter = DoubleLineCounter(_make_config())
    base_time = datetime(2026, 11, 26, 8, 0, 0, tzinfo=UTC)

    in_path = [0.35, 0.45, 0.55, 0.60, 0.72]
    out_path = [0.80, 0.70, 0.60, 0.54, 0.42]

    events = []
    for step, (y_in, y_out) in enumerate(zip(in_path, out_path, strict=True)):
        events.extend(
            counter.update(
                [_make_obj(1, 0.5, y_in), _make_obj(2, 0.6, y_out)],
                now_monotonic=step * 0.1,
                captured_at_utc=base_time,
            )
        )

    assert counter.count_in == 1
    assert counter.count_out == 1
    assert len(events) == 2
    by_track = {event.track_id: event for event in events}
    assert by_track[1].direction == Direction.IN
    assert by_track[2].direction == Direction.OUT
    assert by_track[1].to_payload()["vehicle_type"] == "four_wheeler"


def test_reversed_in_direction_flips_in_and_out() -> None:
    counter = DoubleLineCounter(_make_config(in_direction=InDirection.EXIT_TO_ENTRY))
    for step, y in enumerate([0.40, 0.52, 0.60, 0.72]):
        counter.update([_make_obj(10, 0.5, y)], now_monotonic=step * 0.1)

    assert counter.count_in == 0
    assert counter.count_out == 1


def test_stop_and_jitter_on_entry_line_counts_only_once_after_exit() -> None:
    counter = DoubleLineCounter(_make_config(min_track_frames=4))

    # Vehicle stops near entry_line (y=0.50) and jitters back and forth across it.
    jitter_path = [0.46, 0.51, 0.49, 0.52, 0.48, 0.51, 0.49, 0.52]
    for step, y in enumerate(jitter_path):
        events = counter.update([_make_obj(7, 0.5, y)], now_monotonic=step * 0.1)
        assert events == []

    assert counter.count_in == 0
    assert counter.count_out == 0

    # Barrier opens and vehicle moves smoothly past exit_line (y=0.65).
    for step, y in enumerate([0.58, 0.68, 0.75], start=len(jitter_path)):
        counter.update([_make_obj(7, 0.5, y)], now_monotonic=step * 0.1)

    assert counter.count_in == 1
    assert counter.count_out == 0


def test_reverse_and_reenter_same_track_is_not_double_counted() -> None:
    counter = DoubleLineCounter(_make_config(min_track_frames=3, count_ttl_seconds=180.0))

    path = [0.40, 0.55, 0.70, 0.55, 0.40, 0.55, 0.72]
    for step, y in enumerate(path):
        counter.update([_make_obj(42, 0.5, y)], now_monotonic=step * 0.2)

    assert counter.count_in == 1
    assert counter.count_out == 0


def test_ghost_detection_shorter_than_min_track_frames_is_ignored() -> None:
    counter = DoubleLineCounter(_make_config(min_track_frames=4))

    # Jumps across both lines in just 2 frames, then vanishes.
    counter.update([_make_obj(99, 0.5, 0.40)], now_monotonic=0.0)
    events = counter.update([_make_obj(99, 0.5, 0.75)], now_monotonic=0.1)

    assert events == []
    assert counter.count_in == 0
    assert counter.count_out == 0


def test_fast_vehicle_crossing_both_lines_in_one_step_counts_when_track_matures() -> None:
    counter = DoubleLineCounter(_make_config(min_track_frames=3))

    assert counter.update([_make_obj(55, 0.5, 0.40)], now_monotonic=0.0) == []
    assert counter.update([_make_obj(55, 0.5, 0.75)], now_monotonic=0.1) == []
    events = counter.update([_make_obj(55, 0.5, 0.82)], now_monotonic=0.2)

    assert len(events) == 1
    assert events[0].direction == Direction.IN
    assert counter.count_in == 1


def test_ttl_pruning_clears_expired_states_and_counted_tracks() -> None:
    counter = DoubleLineCounter(_make_config(min_track_frames=2, count_ttl_seconds=10.0))

    # Track 1 completes a crossing at t=0.2.
    counter.update([_make_obj(1, 0.5, 0.40)], now_monotonic=0.0)
    counter.update([_make_obj(1, 0.5, 0.72)], now_monotonic=0.2)
    # Track 2 appears once and disappears.
    counter.update([_make_obj(2, 0.5, 0.30)], now_monotonic=0.2)

    assert counter.remembered_counted_tracks == 1
    assert counter.active_track_count == 1

    removed = counter.prune_expired_tracks(now_monotonic=100.0)
    assert removed == 2
    assert counter.remembered_counted_tracks == 0
    assert counter.active_track_count == 0


def test_single_direction_in_mode_ignores_out_crossings() -> None:
    counter = DoubleLineCounter(_make_config(direction_mode=DirectionMode.IN, min_track_frames=3))
    in_path = [0.35, 0.55, 0.72]
    out_path = [0.80, 0.60, 0.42]

    events = []
    for step, (y_in, y_out) in enumerate(zip(in_path, out_path, strict=True)):
        events.extend(
            counter.update([_make_obj(1, 0.5, y_in), _make_obj(2, 0.6, y_out)], now_monotonic=step * 0.1)
        )

    assert counter.count_in == 1
    assert counter.count_out == 0
    assert len(events) == 1
    assert events[0].direction == Direction.IN


def test_single_direction_out_mode_ignores_in_crossings() -> None:
    counter = DoubleLineCounter(_make_config(direction_mode=DirectionMode.OUT, min_track_frames=3))
    in_path = [0.35, 0.55, 0.72]
    out_path = [0.80, 0.60, 0.42]

    events = []
    for step, (y_in, y_out) in enumerate(zip(in_path, out_path, strict=True)):
        events.extend(
            counter.update([_make_obj(1, 0.5, y_in), _make_obj(2, 0.6, y_out)], now_monotonic=step * 0.1)
        )

    assert counter.count_in == 0
    assert counter.count_out == 1
    assert len(events) == 1
    assert events[0].direction == Direction.OUT
