"""Debug video writer overlaying ROI, virtual lines/branches, track IDs, anchors, and counts."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import numpy.typing as npt

from detector_worker.config.camera_schema import CameraConfig
from detector_worker.counter.geometry import normalized_to_pixel
from detector_worker.domain.errors import VideoSourceError
from detector_worker.domain.types import (
    CrossingEvent,
    DirectionMode,
    TrackedObject,
    VehicleType,
)

logger = logging.getLogger(__name__)

_COLOR_ROI = (200, 180, 60)
_COLOR_ENTRY = (0, 215, 255)
_COLOR_EXIT = (80, 220, 100)
_COLOR_R4 = (255, 170, 40)
_COLOR_MOTO = (240, 90, 220)
_COLOR_ANCHOR = (0, 60, 255)
_COLOR_TEXT = (255, 255, 255)
_COLOR_HUD_BG = (20, 22, 26)
_COLOR_HUD_DIVIDER = (70, 74, 82)
_COLOR_WATERMARK_TEXT = (235, 240, 245)


def _hex_to_bgr(raw_hex: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    cleaned = raw_hex.strip().lstrip("#")
    if len(cleaned) != 6:
        return fallback
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError:
        return fallback
    return (b, g, r)


class _FrameWriter(Protocol):
    def write(self, frame: npt.NDArray[np.uint8]) -> None: ...
    def release(self) -> None: ...


class _PyAvH264Writer:
    """Compact browser/WhatsApp-ready H.264 MP4 writer using bundled PyAV libx264."""

    def __init__(self, output_path: Path, fps: float, frame_size: tuple[int, int]) -> None:
        import av

        width, height = frame_size
        # H.264 yuv420p requires even dimensions.
        self._width = width - (width % 2)
        self._height = height - (height % 2)
        rate = Fraction(max(1.0, fps)).limit_denominator(1000)

        self._container = av.open(str(output_path), mode="w", options={"movflags": "faststart"})
        self._stream = self._container.add_stream("libx264", rate=rate)
        self._stream.width = self._width
        self._stream.height = self._height
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"crf": "28", "preset": "veryfast"}

    def write(self, frame: npt.NDArray[np.uint8]) -> None:
        import av

        img = (
            np.asarray(cv2.resize(frame, (self._width, self._height)), dtype=np.uint8)
            if frame.shape[1] != self._width or frame.shape[0] != self._height
            else frame
        )
        video_frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        for packet in self._stream.encode(video_frame):
            self._container.mux(packet)

    def release(self) -> None:
        try:
            for packet in self._stream.encode():
                self._container.mux(packet)
        finally:
            self._container.close()


class _OpenCvWriterAdapter:
    def __init__(self, writer: cv2.VideoWriter) -> None:
        self._writer = writer

    def write(self, frame: npt.NDArray[np.uint8]) -> None:
        self._writer.write(frame)

    def release(self) -> None:
        self._writer.release()


def _open_video_writer(
    output_path: Path,
    fps: float,
    frame_size: tuple[int, int],
) -> _FrameWriter:
    # Prefer PyAV libx264 (CRF 28 + faststart) for ~20x smaller, browser/mobile-ready MP4s.
    try:
        return _PyAvH264Writer(output_path, fps, frame_size)
    except Exception as exc:
        logger.warning(
            "PyAV H.264 writer unavailable, falling back to OpenCV VideoWriter",
            extra={"error": str(exc)},
        )

    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter.fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, max(1.0, fps), frame_size)
        if writer.isOpened():
            return _OpenCvWriterAdapter(writer)
        writer.release()
    raise VideoSourceError(f"failed to open debug video writer: {output_path}")


class DebugVideoAnnotator:
    """Draws visual diagnostics onto frames and writes them to an MP4 file."""

    def __init__(
        self,
        output_path: Path,
        camera_config: CameraConfig,
        frame_width: int,
        frame_height: int,
        fps: float,
        *,
        watermark: str | None = None,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = _open_video_writer(output_path, fps, (frame_width, frame_height))
        self._config = camera_config
        self._width = frame_width
        self._height = frame_height
        self._watermark = watermark.strip() if watermark and watermark.strip() else None
        self._branch_colors: dict[str, tuple[int, int, int]] = {
            branch.id: _hex_to_bgr(branch.color, _COLOR_EXIT)
            for branch in camera_config.counting_zone.branches
        }
        for lane in camera_config.counting_zone.lanes:
            self._branch_colors[lane.id] = _hex_to_bgr(lane.color, _COLOR_EXIT)
        self._trails: dict[int, deque[tuple[int, int]]] = {}
        self._counted_tracks: dict[int, tuple[str, tuple[int, int, int]]] = {}

    def write_frame(
        self,
        frame: npt.NDArray[np.uint8],
        tracked_objects: Sequence[TrackedObject],
        count_in: int,
        count_out: int,
        frame_index: int,
        *,
        counts_by_lane: Mapping[str, int] | None = None,
        events: Sequence[CrossingEvent] | None = None,
    ) -> None:
        if events:
            for event in events:
                tag = (event.lane_label or event.direction.value).upper()
                color = (
                    self._branch_colors.get(event.lane_code, _COLOR_EXIT)
                    if event.lane_code
                    else _COLOR_EXIT
                )
                self._counted_tracks[event.track_id] = (tag, color)

        canvas = frame.copy()
        self._draw_roi(canvas)
        self._draw_counting_zone(canvas)
        self._draw_tracked_objects(canvas, tracked_objects)
        self._draw_hud(canvas, count_in, count_out, frame_index, counts_by_lane=counts_by_lane)
        self._writer.write(canvas)

    def close(self) -> None:
        self._writer.release()

    def _draw_roi(self, canvas: npt.NDArray[np.uint8]) -> None:
        roi_points = self._config.roi_points()
        if len(roi_points) < 3:
            return
        pixel_pts = np.array(
            [normalized_to_pixel(pt, self._width, self._height) for pt in roi_points],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pixel_pts], isClosed=True, color=_COLOR_ROI, thickness=2)

    def _draw_counting_zone(self, canvas: npt.NDArray[np.uint8]) -> None:
        if self._config.counting_zone.lanes:
            for lane in self._config.counting_zone.lanes:
                ea, eb = lane.entry_segment()
                xa, xb = lane.exit_segment()
                ep1 = normalized_to_pixel(ea, self._width, self._height)
                ep2 = normalized_to_pixel(eb, self._width, self._height)
                xp1 = normalized_to_pixel(xa, self._width, self._height)
                xp2 = normalized_to_pixel(xb, self._width, self._height)
                color = _hex_to_bgr(lane.color, _COLOR_EXIT)
                cv2.line(canvas, ep1, ep2, _COLOR_ENTRY, 2, cv2.LINE_AA)
                cv2.line(canvas, xp1, xp2, color, 3, cv2.LINE_AA)
                e_mid = ((ep1[0] + ep2[0]) // 2, (ep1[1] + ep2[1]) // 2)
                x_mid = ((xp1[0] + xp2[0]) // 2, (xp1[1] + xp2[1]) // 2)
                cv2.arrowedLine(canvas, e_mid, x_mid, color, 2, cv2.LINE_AA, tipLength=0.14)
                cv2.putText(
                    canvas,
                    f"{lane.label.upper()} 1",
                    (ep1[0] + 6, max(18, ep1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    _COLOR_ENTRY,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    f"{lane.label.upper()} ({lane.direction.value.upper()})",
                    (xp1[0] + 6, max(18, xp1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            return

        entry_a, entry_b = self._config.counting_zone.entry_segment()
        ep1 = normalized_to_pixel(entry_a, self._width, self._height)
        ep2 = normalized_to_pixel(entry_b, self._width, self._height)
        cv2.line(canvas, ep1, ep2, _COLOR_ENTRY, 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "IN 1 (ENTRY)" if self._config.counting_zone.branches else "ENTRY",
            (ep1[0] + 6, max(18, ep1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            _COLOR_ENTRY,
            2,
            cv2.LINE_AA,
        )

        if self._config.counting_zone.branches:
            for branch in self._config.counting_zone.branches:
                ba, bb = branch.segment()
                bp1 = normalized_to_pixel(ba, self._width, self._height)
                bp2 = normalized_to_pixel(bb, self._width, self._height)
                color = _hex_to_bgr(branch.color, _COLOR_EXIT)
                cv2.line(canvas, bp1, bp2, color, 3, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    branch.label.upper(),
                    (bp1[0] + 6, max(18, bp1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            return

        exit_a, exit_b = self._config.counting_zone.exit_segment()
        xp1 = normalized_to_pixel(exit_a, self._width, self._height)
        xp2 = normalized_to_pixel(exit_b, self._width, self._height)
        cv2.line(canvas, xp1, xp2, _COLOR_EXIT, 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "EXIT",
            (xp1[0] + 6, max(18, xp1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            _COLOR_EXIT,
            2,
            cv2.LINE_AA,
        )

    def _draw_tracked_objects(
        self,
        canvas: npt.NDArray[np.uint8],
        tracked_objects: Sequence[TrackedObject],
    ) -> None:
        active_ids = {obj.track_id for obj in tracked_objects}
        if len(self._trails) > 128:
            for stale_id in [tid for tid in self._trails if tid not in active_ids]:
                del self._trails[stale_id]

        for obj in tracked_objects:
            counted_info = self._counted_tracks.get(obj.track_id)
            if counted_info is not None:
                tag, color = counted_info
                thickness = 3
                label = f"#{obj.track_id} OK:{tag} {obj.confidence:.2f}"
            else:
                color = _COLOR_R4 if obj.vehicle_type == VehicleType.FOUR_WHEELER else _COLOR_MOTO
                thickness = 2
                short_cls = "R4" if obj.vehicle_type == VehicleType.FOUR_WHEELER else "MOTO"
                label = f"#{obj.track_id} {short_cls} {obj.confidence:.2f}"

            p1 = (int(obj.bbox.x1), int(obj.bbox.y1))
            p2 = (int(obj.bbox.x2), int(obj.bbox.y2))
            cv2.rectangle(canvas, p1, p2, color, thickness)

            anchor_px = normalized_to_pixel(obj.anchor, self._width, self._height)
            trail = self._trails.setdefault(obj.track_id, deque(maxlen=12))
            trail.append(anchor_px)
            if len(trail) >= 2:
                pts = np.array(trail, dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2)

            cv2.circle(canvas, anchor_px, 4, _COLOR_ANCHOR, -1)
            cv2.putText(
                canvas,
                label,
                (p1[0], max(16, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

    def _draw_hud(
        self,
        canvas: npt.NDArray[np.uint8],
        count_in: int,
        count_out: int,
        frame_index: int,
        *,
        counts_by_lane: Mapping[str, int] | None = None,
    ) -> None:
        lanes = self._config.counting_zone.lanes
        branches = self._config.counting_zone.branches
        hud_items = lanes if lanes else branches
        branch_lines = len(hud_items) if hud_items else 0
        x1, y1, x2 = 12, 12, 336
        y2 = 98 + (branch_lines * 22) + (34 if self._watermark else 0)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), _COLOR_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.76, canvas, 0.24, 0.0, dst=canvas)
        cv2.rectangle(canvas, (x1, y1), (x1 + 4, y2), _COLOR_EXIT, -1)

        cv2.putText(
            canvas,
            f"CAM: {self._config.camera_id}",
            (26, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            _COLOR_TEXT,
            1,
            cv2.LINE_AA,
        )

        mode = self._config.counting_zone.direction_mode
        if lanes:
            has_in = any(lane.direction.value == "in" for lane in lanes)
            has_out = any(lane.direction.value == "out" for lane in lanes)
            if has_in and has_out:
                count_text = f"IN: {count_in}   OUT: {count_out}"
            elif has_out:
                count_text = f"TOTAL OUT: {count_out}"
            else:
                count_text = f"TOTAL IN: {count_in}"
        elif branches or mode == DirectionMode.IN:
            count_text = f"TOTAL IN: {count_in}"
        elif mode == DirectionMode.OUT:
            count_text = f"OUT: {count_out}"
        else:
            count_text = f"IN: {count_in}   OUT: {count_out}"
        cv2.putText(
            canvas,
            count_text,
            (26, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            _COLOR_EXIT,
            2,
            cv2.LINE_AA,
        )

        cursor_y = 87
        if lanes:
            for lane in lanes:
                lane_count = (counts_by_lane or {}).get(lane.id, 0)
                color = _hex_to_bgr(lane.color, _COLOR_EXIT)
                cv2.putText(
                    canvas,
                    f"{lane.label} ({lane.direction.value.upper()}): {lane_count}",
                    (26, cursor_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cursor_y += 22
        else:
            for branch in branches:
                branch_count = (counts_by_lane or {}).get(branch.id, 0)
                color = _hex_to_bgr(branch.color, _COLOR_EXIT)
                cv2.putText(
                    canvas,
                    f"{branch.label}: {branch_count}",
                    (26, cursor_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cursor_y += 22

        cv2.putText(
            canvas,
            f"FRAME: {frame_index}",
            (26, cursor_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (180, 184, 194),
            1,
            cv2.LINE_AA,
        )

        if self._watermark is None:
            return
        divider_y = cursor_y + 11
        cv2.line(canvas, (26, divider_y), (x2 - 14, divider_y), _COLOR_HUD_DIVIDER, 1, cv2.LINE_AA)
        cv2.circle(canvas, (31, divider_y + 18), 4, _COLOR_ENTRY, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            self._watermark,
            (43, divider_y + 23),
            cv2.FONT_HERSHEY_DUPLEX,
            0.58,
            _COLOR_WATERMARK_TEXT,
            1,
            cv2.LINE_AA,
        )
