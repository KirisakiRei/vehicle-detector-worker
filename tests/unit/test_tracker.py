from __future__ import annotations

from detector_worker.counter.tracker import ByteTracker
from detector_worker.domain.types import BoundingBox, Detection, VehicleType


def _det(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    conf: float = 0.85,
    vehicle_type: VehicleType = VehicleType.FOUR_WHEELER,
) -> Detection:
    return Detection(
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        vehicle_type=vehicle_type,
        confidence=conf,
    )


def test_tracker_preserves_track_id_across_smooth_motion() -> None:
    tracker = ByteTracker(frame_rate=10.0, high_conf_threshold=0.35)
    ids: list[int] = []

    for step in range(5):
        y = 100.0 + step * 15.0
        tracked = tracker.update([_det(200.0, y, 300.0, y + 80.0)], 1280, 720)
        assert len(tracked) == 1
        ids.append(tracked[0].track_id)

    assert len(set(ids)) == 1


def test_tracker_rescues_low_confidence_detection_in_stage2() -> None:
    tracker = ByteTracker(
        frame_rate=10.0,
        high_conf_threshold=0.40,
        low_conf_threshold=0.10,
    )

    first = tracker.update([_det(200.0, 200.0, 300.0, 280.0, conf=0.85)], 1280, 720)
    assert len(first) == 1
    initial_id = first[0].track_id

    # Confidence drops briefly (e.g. partial occlusion by gate barrier).
    second = tracker.update([_det(202.0, 205.0, 302.0, 285.0, conf=0.18)], 1280, 720)
    assert len(second) == 1
    assert second[0].track_id == initial_id


def test_tracker_recovers_after_brief_full_occlusion() -> None:
    tracker = ByteTracker(frame_rate=10.0, track_buffer_seconds=2.0, high_conf_threshold=0.35)

    t1 = tracker.update([_det(300.0, 300.0, 420.0, 390.0)], 1280, 720)
    initial_id = t1[0].track_id

    # Vehicle completely occluded for 5 frames while stopped at barrier.
    for _ in range(5):
        assert tracker.update([], 1280, 720) == []

    # Reappears at nearly the same position.
    t_reappear = tracker.update([_det(302.0, 302.0, 422.0, 392.0)], 1280, 720)
    assert len(t_reappear) == 1
    assert t_reappear[0].track_id == initial_id


def test_tracker_separates_four_wheeler_and_motorcycle() -> None:
    tracker = ByteTracker(frame_rate=10.0, high_conf_threshold=0.35)

    first = tracker.update(
        [_det(100.0, 100.0, 220.0, 200.0, vehicle_type=VehicleType.FOUR_WHEELER)],
        1280,
        720,
    )
    second = tracker.update(
        [_det(100.0, 100.0, 220.0, 200.0, vehicle_type=VehicleType.MOTORCYCLE)],
        1280,
        720,
    )

    assert len(first) == 1
    assert len(second) == 1
    assert second[0].track_id != first[0].track_id


def test_tracker_rescues_recently_lost_track_with_low_conf_and_proximity() -> None:
    tracker = ByteTracker(frame_rate=12.0, track_buffer_seconds=3.0, high_conf_threshold=0.35)

    t1 = tracker.update([_det(300.0, 200.0, 420.0, 320.0, conf=0.85)], 1280, 720)
    track_id = t1[0].track_id

    # Miss 2 frames completely, then reappear at low conf (0.22) slightly shifted.
    assert tracker.update([], 1280, 720) == []
    assert tracker.update([], 1280, 720) == []
    rescued = tracker.update([_det(315.0, 215.0, 435.0, 335.0, conf=0.22)], 1280, 720)
    assert len(rescued) == 1
    assert rescued[0].track_id == track_id

    # Miss 8 frames while turning sharply (IoU < 0.20), reappear high-conf nearby -> Stage 3 rescue.
    for _ in range(8):
        tracker.update([], 1280, 720)
    turned = tracker.update([_det(390.0, 240.0, 510.0, 360.0, conf=0.78)], 1280, 720)
    assert len(turned) == 1
    assert turned[0].track_id == track_id
