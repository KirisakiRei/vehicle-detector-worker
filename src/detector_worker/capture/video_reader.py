"""Deterministic MP4 video reader for reproducible accuracy testing, trimming, and evaluation."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from detector_worker.domain.errors import VideoSourceError
from detector_worker.domain.types import FramePacket, VideoMetadata


def probe_video_metadata(video_path: Path) -> VideoMetadata:
    if not video_path.exists():
        raise VideoSourceError(f"video file does not exist: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoSourceError(f"failed to open video file: {video_path}")

    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    if width <= 0 or height <= 0:
        raise VideoSourceError(f"invalid video dimensions ({width}x{height}): {video_path}")
    if source_fps <= 0.0:
        source_fps = 25.0

    return VideoMetadata(
        source_path=str(video_path),
        width=width,
        height=height,
        source_fps=source_fps,
        total_frames=max(0, total_frames),
    )


class DeterministicVideoReader:
    """Reads an MP4 sequentially using a constant frame stride with optional start/end trim."""

    def __init__(
        self,
        video_path: Path,
        camera_id: str,
        target_fps: float,
        *,
        max_frames: int | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
    ) -> None:
        if target_fps <= 0.0:
            raise ValueError("target_fps must be positive")
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be positive when specified")
        if start_seconds is not None and start_seconds < 0.0:
            raise ValueError("start_seconds must be non-negative")
        if end_seconds is not None and end_seconds <= 0.0:
            raise ValueError("end_seconds must be positive")
        if (
            start_seconds is not None
            and end_seconds is not None
            and end_seconds <= start_seconds
        ):
            raise ValueError("end_seconds must be greater than start_seconds")

        self._video_path = video_path
        self._camera_id = camera_id
        self._target_fps = target_fps
        self._max_frames = max_frames
        self._start_seconds = start_seconds
        self._end_seconds = end_seconds
        self._metadata = probe_video_metadata(video_path)
        self._capture: cv2.VideoCapture | None = None

    @property
    def metadata(self) -> VideoMetadata:
        return self._metadata

    @property
    def frame_stride(self) -> int:
        if self._metadata.source_fps <= self._target_fps:
            return 1
        return max(1, round(self._metadata.source_fps / self._target_fps))

    @property
    def effective_fps(self) -> float:
        return self._metadata.source_fps / self.frame_stride

    @property
    def expected_processed_frames(self) -> int:
        source_fps = self._metadata.source_fps
        total_duration = (
            self._metadata.total_frames / source_fps if source_fps > 0 else 0.0
        )
        start_s = self._start_seconds or 0.0
        end_s = (
            min(self._end_seconds, total_duration)
            if self._end_seconds is not None and total_duration > 0
            else total_duration
        )
        span_s = max(0.0, end_s - start_s)
        est = max(1, int(round(span_s * self.effective_fps))) if span_s > 0 else 1
        if self._max_frames is not None:
            return min(est, self._max_frames)
        return est

    def frames(self) -> Iterator[FramePacket]:
        capture = cv2.VideoCapture(str(self._video_path))
        if not capture.isOpened():
            capture.release()
            raise VideoSourceError(f"failed to open video file: {self._video_path}")

        self._capture = capture
        stride = self.frame_stride
        source_fps = self._metadata.source_fps
        base_utc = datetime.now(UTC)

        raw_index = 0
        if self._start_seconds is not None and self._start_seconds > 0.0:
            capture.set(cv2.CAP_PROP_POS_MSEC, self._start_seconds * 1000.0)
            pos_frame = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))
            raw_index = max(0, pos_frame)

        start_index = raw_index
        yielded = 0

        try:
            while True:
                if self._max_frames is not None and yielded >= self._max_frames:
                    break

                elapsed_seconds = raw_index / source_fps
                if self._end_seconds is not None and elapsed_seconds > self._end_seconds:
                    break

                # Use grab() for skipped frames to avoid unnecessary decode cost.
                if ((raw_index - start_index) % stride) != 0:
                    if not capture.grab():
                        break
                    raw_index += 1
                    continue

                ok, frame = capture.read()
                if not ok or frame is None:
                    break

                if self._start_seconds is not None and elapsed_seconds + (1.0 / source_fps) < self._start_seconds:
                    raw_index += 1
                    continue

                yield FramePacket(
                    camera_id=self._camera_id,
                    frame_index=raw_index,
                    timestamp_monotonic=elapsed_seconds,
                    captured_at_utc=base_utc + timedelta(seconds=elapsed_seconds),
                    frame=np.asarray(frame, dtype=np.uint8),
                )
                raw_index += 1
                yielded += 1
        finally:
            self.close()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
