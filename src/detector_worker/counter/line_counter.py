"""Pure-logic double-line and multi-branch hysteresis vehicle counter with TTL anti double-count."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from detector_worker.config.camera_schema import (
    CameraConfig,
    CountingBranchSchema,
    CountingLaneSchema,
)
from detector_worker.counter.geometry import (
    bbox_iou,
    point_distance,
    point_in_polygon,
    segment_intersection_t,
    signed_distance_to_line,
)
from detector_worker.domain.types import (
    BoundingBox,
    CrossingEvent,
    Direction,
    DirectionMode,
    InDirection,
    NormalizedPoint,
    TrackedObject,
    VehicleType,
)

LineLabel = Literal["entry", "exit"]
TransitionKind = Literal["entry_to_exit", "exit_to_entry"]

_LOCAL_HYSTERESIS_MARGIN = 0.025
_LOCAL_MIN_NET_TRAVEL = 0.05
_OUTSIDE_ORIGIN_MARGIN = 0.015
_DEDUP_WINDOW_SECONDS = 0.75
_DEDUP_MIN_IOU = 0.30
_DEDUP_MAX_ANCHOR_DIST = 0.08


def _segment_projection_u(
    point: NormalizedPoint,
    seg_start: NormalizedPoint,
    seg_end: NormalizedPoint,
) -> float:
    dx = seg_end.x - seg_start.x
    dy = seg_end.y - seg_start.y
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return 0.0
    return ((point.x - seg_start.x) * dx + (point.y - seg_start.y) * dy) / len_sq


@dataclass(slots=True)
class _TrackState:
    frame_count: int
    first_point: NormalizedPoint
    last_point: NormalizedPoint
    last_seen_monotonic: float
    first_crossed_line: LineLabel | None = None
    pending_transition: TransitionKind | None = None
    pending_branch: CountingBranchSchema | None = None
    origin_outside_branch: bool = False
    local_branch_crossed: CountingBranchSchema | None = None
    armed_lane_ids: set[str] = field(default_factory=set)
    origin_outside_lane_ids: set[str] = field(default_factory=set)
    local_lane_crossed: CountingLaneSchema | None = None
    pending_lane: CountingLaneSchema | None = None


@dataclass(frozen=True, slots=True)
class _OrientedBranch:
    branch: CountingBranchSchema
    segment: tuple[NormalizedPoint, NormalizedPoint]
    forward_sign: float

    def oriented_distance(self, point: NormalizedPoint) -> float:
        return signed_distance_to_line(point, self.segment[0], self.segment[1]) * self.forward_sign


@dataclass(frozen=True, slots=True)
class _OrientedLane:
    lane: CountingLaneSchema
    entry_segment: tuple[NormalizedPoint, NormalizedPoint]
    exit_segment: tuple[NormalizedPoint, NormalizedPoint]
    entry_mid: NormalizedPoint
    exit_forward_sign: float

    def oriented_exit_distance(self, point: NormalizedPoint) -> float:
        return (
            signed_distance_to_line(point, self.exit_segment[0], self.exit_segment[1])
            * self.exit_forward_sign
        )


class DoubleLineCounter:
    """Counts vehicles via double-line hysteresis or multi-branch entry + ID-switch recovery."""

    def __init__(
        self,
        camera_config: CameraConfig,
        *,
        prune_interval_seconds: float = 10.0,
    ) -> None:
        self._config = camera_config
        self._roi_polygon = camera_config.roi_points()
        self._entry_line = camera_config.counting_zone.entry_segment()
        self._exit_line = camera_config.counting_zone.exit_segment()
        entry_mid = NormalizedPoint(
            x=(self._entry_line[0].x + self._entry_line[1].x) * 0.5,
            y=(self._entry_line[0].y + self._entry_line[1].y) * 0.5,
        )
        oriented_branches: list[_OrientedBranch] = []
        for branch in camera_config.counting_zone.branches:
            seg = branch.segment()
            entry_dist = signed_distance_to_line(entry_mid, seg[0], seg[1])
            forward_sign = -1.0 if entry_dist >= 0.0 else 1.0
            oriented_branches.append(
                _OrientedBranch(branch=branch, segment=seg, forward_sign=forward_sign)
            )
        self._branches: tuple[_OrientedBranch, ...] = tuple(oriented_branches)
        oriented_lanes: list[_OrientedLane] = []
        for lane in camera_config.counting_zone.lanes:
            l_entry = lane.entry_segment()
            l_exit = lane.exit_segment()
            l_entry_mid = NormalizedPoint(
                x=(l_entry[0].x + l_entry[1].x) * 0.5,
                y=(l_entry[0].y + l_entry[1].y) * 0.5,
            )
            l_entry_dist = signed_distance_to_line(l_entry_mid, l_exit[0], l_exit[1])
            l_forward_sign = -1.0 if l_entry_dist >= 0.0 else 1.0
            oriented_lanes.append(
                _OrientedLane(
                    lane=lane,
                    entry_segment=l_entry,
                    exit_segment=l_exit,
                    entry_mid=l_entry_mid,
                    exit_forward_sign=l_forward_sign,
                )
            )
        self._lanes: tuple[_OrientedLane, ...] = tuple(oriented_lanes)
        self._in_direction = camera_config.counting_zone.in_direction
        self._direction_mode = camera_config.counting_zone.direction_mode
        self._min_track_frames = camera_config.min_track_frames
        self._count_ttl_seconds = camera_config.count_ttl_seconds
        self._state_ttl_seconds = max(camera_config.track_buffer_seconds * 2.0, 30.0)
        self._prune_interval_seconds = prune_interval_seconds

        self._track_states: dict[int, _TrackState] = {}
        self._counted_tracks: dict[int, float] = {}
        self._recent_events: list[tuple[str, float, BoundingBox, NormalizedPoint]] = []
        self._last_prune_monotonic: float | None = None

        self.count_in: int = 0
        self.count_out: int = 0
        self.counts_by_vehicle_type: dict[str, dict[str, int]] = {
            VehicleType.FOUR_WHEELER.value: {Direction.IN.value: 0, Direction.OUT.value: 0},
            VehicleType.MOTORCYCLE.value: {Direction.IN.value: 0, Direction.OUT.value: 0},
        }
        if self._lanes:
            self.counts_by_lane: dict[str, int] = {ol.lane.id: 0 for ol in self._lanes}
        else:
            self.counts_by_lane = {ob.branch.id: 0 for ob in self._branches}

    @property
    def active_track_count(self) -> int:
        return len(self._track_states)

    @property
    def remembered_counted_tracks(self) -> int:
        return len(self._counted_tracks)

    def update(
        self,
        tracked_objects: Sequence[TrackedObject],
        now_monotonic: float,
        captured_at_utc: datetime | None = None,
    ) -> list[CrossingEvent]:
        self._maybe_prune(now_monotonic)
        if not tracked_objects:
            return []

        event_time = captured_at_utc or datetime.now(UTC)
        events: list[CrossingEvent] = []
        for obj in tracked_objects:
            event = self._process_object(obj, now_monotonic, event_time)
            if event is not None:
                events.append(event)
        return events

    def prune_expired_tracks(self, now_monotonic: float) -> int:
        removed = 0
        expired_states = [
            track_id
            for track_id, state in self._track_states.items()
            if (now_monotonic - state.last_seen_monotonic) > self._state_ttl_seconds
        ]
        for track_id in expired_states:
            del self._track_states[track_id]
            removed += 1

        expired_counted = [
            track_id
            for track_id, counted_at in self._counted_tracks.items()
            if (now_monotonic - counted_at) > self._count_ttl_seconds
        ]
        for track_id in expired_counted:
            del self._counted_tracks[track_id]
            removed += 1

        self._last_prune_monotonic = now_monotonic
        return removed

    def _maybe_prune(self, now_monotonic: float) -> None:
        if self._last_prune_monotonic is None:
            self._last_prune_monotonic = now_monotonic
            return
        if (now_monotonic - self._last_prune_monotonic) >= self._prune_interval_seconds:
            self.prune_expired_tracks(now_monotonic)

    def _process_object(
        self,
        obj: TrackedObject,
        now_monotonic: float,
        captured_at_utc: datetime,
    ) -> CrossingEvent | None:
        if obj.track_id in self._counted_tracks:
            return None

        state = self._track_states.get(obj.track_id)
        if state is None:
            origin_outside = self._is_origin_outside_any_branch(obj.anchor)
            origin_outside_lanes = self._find_lanes_origin_outside(obj.anchor)
            self._track_states[obj.track_id] = _TrackState(
                frame_count=1,
                first_point=obj.anchor,
                last_point=obj.anchor,
                last_seen_monotonic=now_monotonic,
                origin_outside_branch=origin_outside,
                origin_outside_lane_ids=origin_outside_lanes,
            )
            return None

        prev_point = state.last_point
        state.frame_count += 1
        state.last_point = obj.anchor
        state.last_seen_monotonic = now_monotonic

        # Enforce ROI cleanly without dropping tracks crossing right at the ROI edge.
        if self._roi_polygon and not (
            point_in_polygon(prev_point, self._roi_polygon)
            or point_in_polygon(obj.anchor, self._roi_polygon)
        ):
            return None

        if self._lanes:
            return self._process_multi_lane(
                obj, state, prev_point, now_monotonic, captured_at_utc
            )

        if self._branches:
            return self._process_multi_branch(
                obj, state, prev_point, now_monotonic, captured_at_utc
            )

        transition = self._detect_transition(state, prev_point, obj.anchor)
        if transition is not None:
            state.pending_transition = transition

        if state.pending_transition is None:
            return None

        if state.frame_count < self._min_track_frames:
            return None

        direction = self._map_transition_to_direction(state.pending_transition)
        if not self._is_direction_enabled(direction):
            # Single-lane gate ignores reverse-direction movement without locking the track.
            state.first_crossed_line = None
            state.pending_transition = None
            return None

        if self._is_spatial_duplicate(direction.value, now_monotonic, obj.bbox, obj.anchor):
            self._counted_tracks[obj.track_id] = now_monotonic
            del self._track_states[obj.track_id]
            return None

        self._counted_tracks[obj.track_id] = now_monotonic
        self._record_recent_event(direction.value, now_monotonic, obj.bbox, obj.anchor)
        del self._track_states[obj.track_id]
        self._increment_counters(obj.vehicle_type, direction)
        return self._build_event(obj, direction, captured_at_utc)

    def _is_origin_outside_any_branch(self, point: NormalizedPoint) -> bool:
        for ob in self._branches:
            u = _segment_projection_u(point, ob.segment[0], ob.segment[1])
            if -0.25 <= u <= 1.25 and ob.oriented_distance(point) > _OUTSIDE_ORIGIN_MARGIN:
                return True
        return False

    def _find_lanes_origin_outside(self, point: NormalizedPoint) -> set[str]:
        outside: set[str] = set()
        for ol in self._lanes:
            u = _segment_projection_u(point, ol.exit_segment[0], ol.exit_segment[1])
            if -0.25 <= u <= 1.25 and ol.oriented_exit_distance(point) > _OUTSIDE_ORIGIN_MARGIN:
                outside.add(ol.lane.id)
        return outside

    def _process_multi_lane(
        self,
        obj: TrackedObject,
        state: _TrackState,
        prev_point: NormalizedPoint,
        now_monotonic: float,
        captured_at_utc: datetime,
    ) -> CrossingEvent | None:
        if state.pending_lane is None:
            armed_match: _OrientedLane | None = None
            armed_match_t: float | None = None
            unarmed_matches: list[tuple[float, _OrientedLane]] = []

            for ol in self._lanes:
                t_entry = segment_intersection_t(
                    prev_point,
                    obj.anchor,
                    ol.entry_segment[0],
                    ol.entry_segment[1],
                )
                t_exit = segment_intersection_t(
                    prev_point,
                    obj.anchor,
                    ol.exit_segment[0],
                    ol.exit_segment[1],
                )

                # Same-frame fast crossing: entry -> exit within one frame step.
                if t_entry is not None and t_exit is not None and t_entry < t_exit:
                    state.armed_lane_ids.add(ol.lane.id)
                    if armed_match_t is None or t_exit < armed_match_t:
                        armed_match = ol
                        armed_match_t = t_exit
                    continue

                if t_entry is not None:
                    state.armed_lane_ids.add(ol.lane.id)

                if t_exit is None:
                    continue

                prev_d = ol.oriented_exit_distance(prev_point)
                curr_d = ol.oriented_exit_distance(obj.anchor)
                if prev_d > 0.0 and curr_d < 0.0 and ol.lane.id not in state.armed_lane_ids:
                    # Reverse crossing from outside the exit line into the corridor; ignore.
                    state.origin_outside_lane_ids.add(ol.lane.id)
                    continue

                if curr_d >= prev_d:
                    if ol.lane.id in state.armed_lane_ids:
                        if armed_match_t is None or t_exit < armed_match_t:
                            armed_match = ol
                            armed_match_t = t_exit
                    elif ol.lane.id not in state.origin_outside_lane_ids:
                        unarmed_matches.append((t_exit, ol))

            if armed_match is not None:
                state.pending_lane = armed_match.lane
            elif unarmed_matches and not state.armed_lane_ids:
                # ID-switch recovery: choose lane with earliest exit crossing (tie-break by entry proximity).
                unarmed_matches.sort(
                    key=lambda item: (item[0], point_distance(state.first_point, item[1].entry_mid))
                )
                state.local_lane_crossed = unarmed_matches[0][1].lane

            if state.pending_lane is None and state.local_lane_crossed is not None:
                matched_ol = next(
                    (ol for ol in self._lanes if ol.lane.id == state.local_lane_crossed.id),
                    None,
                )
                if matched_ol is not None:
                    curr_d = matched_ol.oriented_exit_distance(obj.anchor)
                    if (
                        curr_d >= _LOCAL_HYSTERESIS_MARGIN
                        and point_distance(state.first_point, obj.anchor) >= _LOCAL_MIN_NET_TRAVEL
                    ):
                        state.pending_lane = state.local_lane_crossed
                    elif curr_d < -_LOCAL_HYSTERESIS_MARGIN:
                        state.local_lane_crossed = None

        if state.pending_lane is None:
            return None

        if state.frame_count < self._min_track_frames:
            return None

        lane = state.pending_lane
        direction = lane.direction
        if self._is_spatial_duplicate(direction.value, now_monotonic, obj.bbox, obj.anchor):
            self._counted_tracks[obj.track_id] = now_monotonic
            del self._track_states[obj.track_id]
            return None

        self._counted_tracks[obj.track_id] = now_monotonic
        self._record_recent_event(direction.value, now_monotonic, obj.bbox, obj.anchor)
        del self._track_states[obj.track_id]
        self._increment_counters(obj.vehicle_type, direction)
        self.counts_by_lane[lane.id] = self.counts_by_lane.get(lane.id, 0) + 1
        return self._build_event(
            obj,
            direction,
            captured_at_utc,
            lane_code=lane.id,
            lane_label=lane.label,
        )

    def _is_spatial_duplicate(
        self,
        lane_key: str,
        now_monotonic: float,
        bbox: BoundingBox,
        anchor: NormalizedPoint,
    ) -> bool:
        self._recent_events = [
            ev for ev in self._recent_events if (now_monotonic - ev[1]) <= _DEDUP_WINDOW_SECONDS
        ]
        for ev_lane, ev_time, ev_bbox, ev_anchor in self._recent_events:
            if ev_lane != lane_key:
                continue
            if (now_monotonic - ev_time) > _DEDUP_WINDOW_SECONDS:
                continue
            if (
                bbox_iou(bbox, ev_bbox) >= _DEDUP_MIN_IOU
                and point_distance(anchor, ev_anchor) <= _DEDUP_MAX_ANCHOR_DIST
            ):
                return True
        return False

    def _record_recent_event(
        self,
        lane_key: str,
        now_monotonic: float,
        bbox: BoundingBox,
        anchor: NormalizedPoint,
    ) -> None:
        self._recent_events.append((lane_key, now_monotonic, bbox, anchor))

    def _process_multi_branch(
        self,
        obj: TrackedObject,
        state: _TrackState,
        prev_point: NormalizedPoint,
        now_monotonic: float,
        captured_at_utc: datetime,
    ) -> CrossingEvent | None:
        t_entry = segment_intersection_t(
            prev_point,
            obj.anchor,
            self._entry_line[0],
            self._entry_line[1],
        )

        earliest_forward_branch: _OrientedBranch | None = None
        earliest_t: float | None = None
        for ob in self._branches:
            t_branch = segment_intersection_t(prev_point, obj.anchor, ob.segment[0], ob.segment[1])
            if t_branch is None:
                continue
            prev_d = ob.oriented_distance(prev_point)
            curr_d = ob.oriented_distance(obj.anchor)
            if prev_d > 0.0 and curr_d < 0.0 and state.first_crossed_line != "entry":
                # Track moved backwards from outside a branch into the interior (e.g. parked bike).
                state.origin_outside_branch = True
                continue
            if curr_d >= prev_d and (earliest_t is None or t_branch < earliest_t):
                earliest_t = t_branch
                earliest_forward_branch = ob

        if state.pending_branch is None:
            if (
                t_entry is not None
                and earliest_forward_branch is not None
                and earliest_t is not None
            ):
                if t_entry < earliest_t:
                    state.first_crossed_line = "entry"
                    state.pending_branch = earliest_forward_branch.branch
            elif t_entry is not None:
                state.first_crossed_line = "entry"
            elif earliest_forward_branch is not None and state.first_crossed_line == "entry":
                state.pending_branch = earliest_forward_branch.branch
            elif earliest_forward_branch is not None and not state.origin_outside_branch:
                # ID-switch recovery: track born inside the interior crossing a branch forward.
                state.local_branch_crossed = earliest_forward_branch.branch

            # Confirm local ID-switch recovery only after clearing downstream hysteresis + travel.
            if state.pending_branch is None and state.local_branch_crossed is not None:
                matched_ob = next(
                    (ob for ob in self._branches if ob.branch.id == state.local_branch_crossed.id),
                    None,
                )
                if matched_ob is not None:
                    curr_d = matched_ob.oriented_distance(obj.anchor)
                    if (
                        curr_d >= _LOCAL_HYSTERESIS_MARGIN
                        and point_distance(state.first_point, obj.anchor) >= _LOCAL_MIN_NET_TRAVEL
                    ):
                        state.pending_branch = state.local_branch_crossed
                    elif curr_d < -_LOCAL_HYSTERESIS_MARGIN:
                        # Backed out past the upstream margin without completing the crossing.
                        state.local_branch_crossed = None

        if state.pending_branch is None:
            return None

        if state.frame_count < self._min_track_frames:
            return None

        branch = state.pending_branch
        if self._is_spatial_duplicate(branch.id, now_monotonic, obj.bbox, obj.anchor):
            self._counted_tracks[obj.track_id] = now_monotonic
            del self._track_states[obj.track_id]
            return None

        direction = Direction.IN
        self._counted_tracks[obj.track_id] = now_monotonic
        self._record_recent_event(branch.id, now_monotonic, obj.bbox, obj.anchor)
        del self._track_states[obj.track_id]
        self._increment_counters(obj.vehicle_type, direction)
        self.counts_by_lane[branch.id] = self.counts_by_lane.get(branch.id, 0) + 1
        return self._build_event(
            obj,
            direction,
            captured_at_utc,
            lane_code=branch.id,
            lane_label=branch.label,
        )

    def _detect_transition(
        self,
        state: _TrackState,
        prev_point: NormalizedPoint,
        curr_point: NormalizedPoint,
    ) -> TransitionKind | None:
        t_entry = segment_intersection_t(
            prev_point,
            curr_point,
            self._entry_line[0],
            self._entry_line[1],
        )
        t_exit = segment_intersection_t(
            prev_point,
            curr_point,
            self._exit_line[0],
            self._exit_line[1],
        )

        # Fast-moving vehicle crossed both virtual lines within a single frame step.
        if t_entry is not None and t_exit is not None:
            if t_entry < t_exit:
                return "entry_to_exit"
            if t_exit < t_entry:
                return "exit_to_entry"
            return None

        if t_entry is not None:
            if state.first_crossed_line == "exit":
                return "exit_to_entry"
            state.first_crossed_line = "entry"
            return None

        if t_exit is not None:
            if state.first_crossed_line == "entry":
                return "entry_to_exit"
            state.first_crossed_line = "exit"
            return None

        return None

    def _map_transition_to_direction(self, transition: TransitionKind) -> Direction:
        if self._in_direction == InDirection.ENTRY_TO_EXIT:
            return Direction.IN if transition == "entry_to_exit" else Direction.OUT
        return Direction.IN if transition == "exit_to_entry" else Direction.OUT

    def _is_direction_enabled(self, direction: Direction) -> bool:
        if self._direction_mode == DirectionMode.BOTH:
            return True
        if self._direction_mode == DirectionMode.IN:
            return direction == Direction.IN
        return direction == Direction.OUT

    def _increment_counters(self, vehicle_type: VehicleType, direction: Direction) -> None:
        if direction == Direction.IN:
            self.count_in += 1
        else:
            self.count_out += 1
        self.counts_by_vehicle_type[vehicle_type.value][direction.value] += 1

    def _build_event(
        self,
        obj: TrackedObject,
        direction: Direction,
        captured_at_utc: datetime,
        *,
        lane_code: str | None = None,
        lane_label: str | None = None,
    ) -> CrossingEvent:
        crossed_at = captured_at_utc.astimezone(UTC).isoformat(timespec="milliseconds").replace(
            "+00:00",
            "Z",
        )
        return CrossingEvent(
            event_id=str(uuid4()),
            site_id=self._config.site_id,
            camera_id=self._config.camera_id,
            gate_type=self._config.gate_type,
            vehicle_type=obj.vehicle_type,
            direction=direction,
            track_id=obj.track_id,
            confidence=obj.confidence,
            crossed_at=crossed_at,
            snapshot_path=None,
            lane_code=lane_code,
            lane_label=lane_label,
        )
