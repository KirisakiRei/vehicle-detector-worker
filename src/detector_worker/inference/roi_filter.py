"""Post-detection polygon ROI filter based on bottom-center anchor points."""

from __future__ import annotations

from collections.abc import Sequence

from detector_worker.counter.geometry import point_in_polygon
from detector_worker.domain.types import Detection, NormalizedPoint


def filter_detections_by_roi(
    detections: Sequence[Detection],
    roi_polygon: Sequence[NormalizedPoint],
    frame_width: int,
    frame_height: int,
) -> list[Detection]:
    if not detections:
        return []

    if not roi_polygon:
        return list(detections)

    kept: list[Detection] = []
    for detection in detections:
        anchor = detection.bbox.bottom_center_normalized(frame_width, frame_height)
        if point_in_polygon(anchor, roi_polygon):
            kept.append(detection)

    return kept
