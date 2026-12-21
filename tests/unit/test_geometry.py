from __future__ import annotations

import pytest

from detector_worker.counter.geometry import (
    normalized_to_pixel,
    pixel_to_normalized,
    point_in_polygon,
    segment_intersection_t,
    segments_intersect,
)
from detector_worker.domain.types import NormalizedPoint


def test_segments_intersect_crossing_perpendicular() -> None:
    t = segment_intersection_t(
        NormalizedPoint(0.5, 0.2),
        NormalizedPoint(0.5, 0.8),
        NormalizedPoint(0.1, 0.5),
        NormalizedPoint(0.9, 0.5),
    )
    assert t is not None
    assert t == pytest.approx(0.5)
    assert segments_intersect(
        NormalizedPoint(0.5, 0.2),
        NormalizedPoint(0.5, 0.8),
        NormalizedPoint(0.1, 0.5),
        NormalizedPoint(0.9, 0.5),
    )


def test_segments_intersect_parallel_returns_false() -> None:
    assert not segments_intersect(
        NormalizedPoint(0.1, 0.4),
        NormalizedPoint(0.9, 0.4),
        NormalizedPoint(0.1, 0.6),
        NormalizedPoint(0.9, 0.6),
    )


def test_segments_intersect_non_overlapping_range_returns_false() -> None:
    assert not segments_intersect(
        NormalizedPoint(0.5, 0.1),
        NormalizedPoint(0.5, 0.4),
        NormalizedPoint(0.1, 0.6),
        NormalizedPoint(0.9, 0.6),
    )


def test_point_in_polygon_empty_allows_all() -> None:
    assert point_in_polygon(NormalizedPoint(0.01, 0.99), [])


def test_point_in_polygon_inside_outside_and_boundary() -> None:
    square = [
        NormalizedPoint(0.2, 0.2),
        NormalizedPoint(0.8, 0.2),
        NormalizedPoint(0.8, 0.8),
        NormalizedPoint(0.2, 0.8),
    ]
    assert point_in_polygon(NormalizedPoint(0.5, 0.5), square)
    assert point_in_polygon(NormalizedPoint(0.2, 0.5), square)
    assert not point_in_polygon(NormalizedPoint(0.1, 0.5), square)
    assert not point_in_polygon(NormalizedPoint(0.9, 0.9), square)


def test_normalized_pixel_round_trip_and_clamping() -> None:
    px, py = normalized_to_pixel(NormalizedPoint(0.5, 0.25), 1001, 501)
    assert (px, py) == (500, 125)

    clamped = pixel_to_normalized(-20.0, 9999.0, 1280, 720)
    assert clamped == NormalizedPoint(0.0, 1.0)
