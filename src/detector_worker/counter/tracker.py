"""Pure NumPy/SciPy ByteTrack implementation (Kalman filter + 2-stage IoU Hungarian matching)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

from detector_worker.domain.types import (
    BoundingBox,
    Detection,
    TrackedObject,
    VehicleType,
)

_HIGH_COST = 1e5


def _bbox_to_cxcywh(bbox: BoundingBox) -> npt.NDArray[np.float64]:
    w = max(1.0, bbox.x2 - bbox.x1)
    h = max(1.0, bbox.y2 - bbox.y1)
    cx = bbox.x1 + 0.5 * w
    cy = bbox.y1 + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def _cxcywh_to_bbox(vec: npt.NDArray[np.float64]) -> BoundingBox:
    cx, cy, w, h = float(vec[0]), float(vec[1]), max(1.0, float(vec[2])), max(1.0, float(vec[3]))
    half_w = 0.5 * w
    half_h = 0.5 * h
    return BoundingBox(x1=cx - half_w, y1=cy - half_h, x2=cx + half_w, y2=cy + half_h)


def _iou_matrix(
    boxes_a: Sequence[BoundingBox],
    boxes_b: Sequence[BoundingBox],
) -> npt.NDArray[np.float64]:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes_a], dtype=np.float64)
    b = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes_b], dtype=np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


class _ConstantVelocityKalman:
    """8-state Kalman filter [cx, cy, w, h, vx, vy, vw, vh] for 2D bounding boxes."""

    def __init__(self, initial_bbox: BoundingBox) -> None:
        self._f = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._f[i, i + 4] = 1.0
        self._h = np.eye(4, 8, dtype=np.float64)

        z = _bbox_to_cxcywh(initial_bbox)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = z

        scale = max(z[2], z[3], 10.0)
        std = np.array(
            [
                0.05 * scale,
                0.05 * scale,
                0.05 * scale,
                0.05 * scale,
                0.10 * scale,
                0.10 * scale,
                0.05 * scale,
                0.05 * scale,
            ],
            dtype=np.float64,
        )
        self.cov = np.diag(std * std)

    def predict(self, *, velocity_decay: float = 1.0) -> BoundingBox:
        if velocity_decay < 1.0:
            self.mean[4:8] *= velocity_decay
        scale = max(float(self.mean[2]), float(self.mean[3]), 10.0)
        q_std = np.array(
            [
                0.025 * scale,
                0.025 * scale,
                0.025 * scale,
                0.025 * scale,
                0.015 * scale,
                0.015 * scale,
                0.01 * scale,
                0.01 * scale,
            ],
            dtype=np.float64,
        )
        q = np.diag(q_std * q_std)
        self.mean = self._f @ self.mean
        self.mean[2] = max(1.0, float(self.mean[2]))
        self.mean[3] = max(1.0, float(self.mean[3]))
        self.cov = self._f @ self.cov @ self._f.T + q
        return _cxcywh_to_bbox(self.mean[:4])

    def update(self, bbox: BoundingBox) -> BoundingBox:
        z = _bbox_to_cxcywh(bbox)
        scale = max(float(self.mean[2]), float(self.mean[3]), 10.0)
        r_std = np.full(4, 0.05 * scale, dtype=np.float64)
        r = np.diag(r_std * r_std)

        projected_mean = self._h @ self.mean
        projected_cov = self._h @ self.cov @ self._h.T + r

        kalman_gain = np.linalg.solve(projected_cov, (self.cov @ self._h.T).T).T
        self.mean = self.mean + kalman_gain @ (z - projected_mean)
        self.mean[2] = max(1.0, float(self.mean[2]))
        self.mean[3] = max(1.0, float(self.mean[3]))
        self.cov = self.cov - kalman_gain @ projected_cov @ kalman_gain.T
        return _cxcywh_to_bbox(self.mean[:4])


@dataclass(slots=True)
class _Track:
    track_id: int
    vehicle_type: VehicleType
    confidence: float
    bbox: BoundingBox
    kalman: _ConstantVelocityKalman
    is_active: bool = True
    frames_since_update: int = 0

    def predict(self) -> None:
        # Damp velocity during occlusion so queued/turning vehicles do not drift off-screen.
        if self.frames_since_update == 0:
            decay = 1.0
        elif self.frames_since_update <= 3:
            decay = 0.75
        else:
            decay = 0.0
        self.bbox = self.kalman.predict(velocity_decay=decay)
        self.frames_since_update += 1

    def apply_detection(self, detection: Detection) -> None:
        self.bbox = self.kalman.update(detection.bbox)
        self.confidence = detection.confidence
        self.vehicle_type = detection.vehicle_type
        self.is_active = True
        self.frames_since_update = 0


def _match_tracks(
    tracks: Sequence[_Track],
    detections: Sequence[Detection],
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not detections:
        return ([], list(range(len(tracks))), list(range(len(detections))))

    iou = _iou_matrix([t.bbox for t in tracks], [d.bbox for d in detections])
    cost = 1.0 - iou

    # Prevent cross-type association (four_wheeler vs motorcycle) on mixed gates.
    for t_idx, track in enumerate(tracks):
        for d_idx, det in enumerate(detections):
            if track.vehicle_type != det.vehicle_type:
                cost[t_idx, d_idx] = _HIGH_COST

    row_indices, col_indices = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    unmatched_tracks = set(range(len(tracks)))
    unmatched_dets = set(range(len(detections)))

    for r_idx, c_idx in zip(row_indices, col_indices, strict=True):
        if cost[r_idx, c_idx] >= _HIGH_COST:
            continue
        if iou[r_idx, c_idx] < min_iou:
            continue
        matched.append((int(r_idx), int(c_idx)))
        unmatched_tracks.discard(int(r_idx))
        unmatched_dets.discard(int(c_idx))

    return (matched, sorted(unmatched_tracks), sorted(unmatched_dets))


def _match_lost_by_proximity(
    tracks: Sequence[_Track],
    detections: Sequence[Detection],
    *,
    max_norm_dist: float = 0.65,
    min_area_ratio: float = 0.40,
    max_area_ratio: float = 2.50,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Re-associate lost tracks using normalized center distance + size consistency."""
    if not tracks or not detections:
        return ([], list(range(len(tracks))), list(range(len(detections))))

    cost = np.full((len(tracks), len(detections)), _HIGH_COST, dtype=np.float64)
    for t_idx, track in enumerate(tracks):
        t_vec = _bbox_to_cxcywh(track.bbox)
        t_area = t_vec[2] * t_vec[3]
        t_diag = float(np.hypot(t_vec[2], t_vec[3]))
        for d_idx, det in enumerate(detections):
            if track.vehicle_type != det.vehicle_type:
                continue
            d_vec = _bbox_to_cxcywh(det.bbox)
            d_area = d_vec[2] * d_vec[3]
            area_ratio = d_area / max(1.0, t_area)
            if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
                continue
            scale = max(t_diag, float(np.hypot(d_vec[2], d_vec[3])), 1.0)
            norm_dist = float(np.hypot(d_vec[0] - t_vec[0], d_vec[1] - t_vec[1])) / scale
            if norm_dist <= max_norm_dist:
                cost[t_idx, d_idx] = norm_dist

    row_indices, col_indices = linear_sum_assignment(cost)
    matched: list[tuple[int, int]] = []
    unmatched_tracks = set(range(len(tracks)))
    unmatched_dets = set(range(len(detections)))
    for r_idx, c_idx in zip(row_indices, col_indices, strict=True):
        if cost[r_idx, c_idx] >= _HIGH_COST:
            continue
        matched.append((int(r_idx), int(c_idx)))
        unmatched_tracks.discard(int(r_idx))
        unmatched_dets.discard(int(c_idx))

    return (matched, sorted(unmatched_tracks), sorted(unmatched_dets))


class ByteTracker:
    """Isolated per-camera ByteTrack tracker with 2-stage IoU + lost-track proximity recovery."""

    def __init__(
        self,
        *,
        frame_rate: float = 15.0,
        track_buffer_seconds: float = 6.0,
        high_conf_threshold: float = 0.35,
        low_conf_threshold: float = 0.10,
        stage1_min_iou: float = 0.20,
        stage2_min_iou: float = 0.30,
        stage2_max_lost_frames: int = 5,
    ) -> None:
        effective_fps = max(1, round(frame_rate))
        self._max_lost_frames = max(effective_fps, round(effective_fps * track_buffer_seconds))
        self._high_conf_threshold = high_conf_threshold
        self._low_conf_threshold = low_conf_threshold
        self._stage1_min_iou = stage1_min_iou
        self._stage2_min_iou = stage2_min_iou
        self._stage2_max_lost_frames = stage2_max_lost_frames
        self._tracks: list[_Track] = []
        self._next_track_id = 1

    def update(
        self,
        detections: Sequence[Detection],
        frame_width: int,
        frame_height: int,
    ) -> list[TrackedObject]:
        for track in self._tracks:
            track.predict()

        high_dets = [d for d in detections if d.confidence >= self._high_conf_threshold]
        low_dets = [
            d
            for d in detections
            if self._low_conf_threshold <= d.confidence < self._high_conf_threshold
        ]

        # Stage 1: match high-confidence detections against all active + lost tracks.
        matched_s1, unmatched_track_indices, unmatched_high_indices = _match_tracks(
            self._tracks,
            high_dets,
            min_iou=self._stage1_min_iou,
        )
        for t_idx, d_idx in matched_s1:
            self._tracks[t_idx].apply_detection(high_dets[d_idx])

        # Stage 2: rescue active and recently occluded tracks using low-confidence detections.
        stage2_indices = [
            idx
            for idx in unmatched_track_indices
            if self._tracks[idx].is_active
            or self._tracks[idx].frames_since_update <= self._stage2_max_lost_frames
        ]
        stage2_tracks = [self._tracks[idx] for idx in stage2_indices]

        matched_s2, still_unmatched_local, _ = _match_tracks(
            stage2_tracks,
            low_dets,
            min_iou=self._stage2_min_iou,
        )
        matched_s2_global: set[int] = set()
        for local_t_idx, d_idx in matched_s2:
            global_t_idx = stage2_indices[local_t_idx]
            self._tracks[global_t_idx].apply_detection(low_dets[d_idx])
            matched_s2_global.add(global_t_idx)

        for local_t_idx in still_unmatched_local:
            global_t_idx = stage2_indices[local_t_idx]
            self._tracks[global_t_idx].is_active = False

        # Stage 3: re-associate remaining high-conf detections with lost tracks by center proximity.
        remaining_lost_indices = [
            idx
            for idx in unmatched_track_indices
            if idx not in matched_s2_global and not self._tracks[idx].is_active
        ]
        if remaining_lost_indices and unmatched_high_indices:
            lost_tracks = [self._tracks[idx] for idx in remaining_lost_indices]
            remaining_high_dets = [high_dets[idx] for idx in unmatched_high_indices]
            matched_s3, _, unmatched_s3_local = _match_lost_by_proximity(
                lost_tracks,
                remaining_high_dets,
            )
            for local_t_idx, local_d_idx in matched_s3:
                global_t_idx = remaining_lost_indices[local_t_idx]
                global_d_idx = unmatched_high_indices[local_d_idx]
                self._tracks[global_t_idx].apply_detection(high_dets[global_d_idx])
            unmatched_high_indices = [unmatched_high_indices[i] for i in unmatched_s3_local]

        # Start new tracks for genuinely unmatched high-confidence detections.
        for d_idx in unmatched_high_indices:
            det = high_dets[d_idx]
            self._tracks.append(
                _Track(
                    track_id=self._next_track_id,
                    vehicle_type=det.vehicle_type,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    kalman=_ConstantVelocityKalman(det.bbox),
                )
            )
            self._next_track_id += 1

        # Retire tracks that have been lost beyond track_buffer_seconds.
        self._tracks = [
            t for t in self._tracks if t.is_active or t.frames_since_update <= self._max_lost_frames
        ]

        return [
            TrackedObject(
                track_id=track.track_id,
                bbox=track.bbox,
                vehicle_type=track.vehicle_type,
                confidence=track.confidence,
                anchor=track.bbox.lower_center_normalized(frame_width, frame_height),
            )
            for track in self._tracks
            if track.is_active
        ]
