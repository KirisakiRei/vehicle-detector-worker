"""Pure 2D geometry helpers for normalized (0.0-1.0) coordinates."""

from __future__ import annotations

from collections.abc import Sequence
from math import hypot

from detector_worker.domain.types import BoundingBox, NormalizedPoint

_EPSILON = 1e-9


def cross_product_2d(
    origin: NormalizedPoint,
    point_a: NormalizedPoint,
    point_b: NormalizedPoint,
) -> float:
    return (point_a.x - origin.x) * (point_b.y - origin.y) - (point_a.y - origin.y) * (
        point_b.x - origin.x
    )


def segment_intersection_t(
    seg_a_start: NormalizedPoint,
    seg_a_end: NormalizedPoint,
    seg_b_start: NormalizedPoint,
    seg_b_end: NormalizedPoint,
) -> float | None:
    """Return parameter t in [0, 1] along segment A where it intersects segment B, or None."""
    r_x = seg_a_end.x - seg_a_start.x
    r_y = seg_a_end.y - seg_a_start.y
    s_x = seg_b_end.x - seg_b_start.x
    s_y = seg_b_end.y - seg_b_start.y

    denominator = r_x * s_y - r_y * s_x
    qp_x = seg_b_start.x - seg_a_start.x
    qp_y = seg_b_start.y - seg_a_start.y

    if abs(denominator) < _EPSILON:
        return None

    t = (qp_x * s_y - qp_y * s_x) / denominator
    u = (qp_x * r_y - qp_y * r_x) / denominator

    if -_EPSILON <= t <= 1.0 + _EPSILON and -_EPSILON <= u <= 1.0 + _EPSILON:
        return min(1.0, max(0.0, t))

    return None


def segments_intersect(
    seg_a_start: NormalizedPoint,
    seg_a_end: NormalizedPoint,
    seg_b_start: NormalizedPoint,
    seg_b_end: NormalizedPoint,
) -> bool:
    return segment_intersection_t(seg_a_start, seg_a_end, seg_b_start, seg_b_end) is not None


def _point_on_segment(
    point: NormalizedPoint,
    seg_start: NormalizedPoint,
    seg_end: NormalizedPoint,
) -> bool:
    if abs(cross_product_2d(seg_start, seg_end, point)) > _EPSILON:
        return False

    min_x = min(seg_start.x, seg_end.x) - _EPSILON
    max_x = max(seg_start.x, seg_end.x) + _EPSILON
    min_y = min(seg_start.y, seg_end.y) - _EPSILON
    max_y = max(seg_start.y, seg_end.y) + _EPSILON
    return min_x <= point.x <= max_x and min_y <= point.y <= max_y


def point_in_polygon(
    point: NormalizedPoint,
    polygon: Sequence[NormalizedPoint],
) -> bool:
    """Return True if point lies inside or on the boundary of polygon. Empty polygon allows all."""
    vertex_count = len(polygon)
    if vertex_count == 0:
        return True

    if vertex_count < 3:
        return False

    inside = False
    j = vertex_count - 1
    for i in range(vertex_count):
        vi = polygon[i]
        vj = polygon[j]
        if _point_on_segment(point, vj, vi):
            return True

        intersects_ray = (vi.y > point.y) != (vj.y > point.y)
        if intersects_ray:
            x_intersect = (vj.x - vi.x) * (point.y - vi.y) / (vj.y - vi.y) + vi.x
            if point.x < x_intersect:
                inside = not inside
        j = i

    return inside


def normalized_to_pixel(
    point: NormalizedPoint,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive")
    px = round(min(1.0, max(0.0, point.x)) * (frame_width - 1))
    py = round(min(1.0, max(0.0, point.y)) * (frame_height - 1))
    return (px, py)


def pixel_to_normalized(
    x: float,
    y: float,
    frame_width: int,
    frame_height: int,
) -> NormalizedPoint:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive")
    return NormalizedPoint(
        x=min(1.0, max(0.0, x / frame_width)),
        y=min(1.0, max(0.0, y / frame_height)),
    )


def point_distance(point_a: NormalizedPoint, point_b: NormalizedPoint) -> float:
    return hypot(point_b.x - point_a.x, point_b.y - point_a.y)


def signed_distance_to_line(
    point: NormalizedPoint,
    line_start: NormalizedPoint,
    line_end: NormalizedPoint,
) -> float:
    """Return signed perpendicular distance from point to infinite line (line_start -> line_end)."""
    length = hypot(line_end.x - line_start.x, line_end.y - line_start.y)
    if length < _EPSILON:
        return 0.0
    return cross_product_2d(line_start, line_end, point) / length


def bbox_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a.x2 - box_a.x1) * max(0.0, box_a.y2 - box_a.y1)
    area_b = max(0.0, box_b.x2 - box_b.x1) * max(0.0, box_b.y2 - box_b.y1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0
