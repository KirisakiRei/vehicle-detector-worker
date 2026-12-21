from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from detector_worker.config.camera_schema import (
    CameraConfig,
    CountingZoneSchema,
    NormalizedPointSchema,
)
from detector_worker.domain.types import BoundingBox, Detection, GateType, VehicleType
from detector_worker.pipeline.video_runner import run_video_pipeline


class _SyntheticMovingVehicleDetector:
    """Emits a single car moving smoothly top-to-bottom across the counting zone."""

    def __init__(self) -> None:
        self._step = 0

    def predict_batch(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        gate_types: Sequence[GateType],
        confidence_thresholds: Sequence[float],
    ) -> list[list[Detection]]:
        del gate_types, confidence_thresholds
        batch: list[list[Detection]] = []
        for _ in frames:
            y2 = 120.0 + self._step * 22.0
            det = Detection(
                bbox=BoundingBox(x1=130.0, y1=max(0.0, y2 - 40.0), x2=190.0, y2=min(239.0, y2)),
                vehicle_type=VehicleType.FOUR_WHEELER,
                confidence=0.90,
            )
            batch.append([det])
            self._step += 1
        return batch


def _write_dummy_mp4(path: Path, frame_count: int = 16, fps: float = 30.0) -> None:
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(frame_count):
        writer.write(frame)
    writer.release()


def test_video_pipeline_end_to_end_with_debug_output(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    debug_path = tmp_path / "debug.mp4"
    _write_dummy_mp4(video_path, frame_count=16, fps=30.0)

    config = CameraConfig(
        camera_id="cam-test-r4",
        site_id="site-test",
        gate_type=GateType.FOUR_WHEELER,
        target_fps=15.0,
        min_track_frames=3,
        counting_zone=CountingZoneSchema(
            entry_line=(
                NormalizedPointSchema(x=0.1, y=0.55),
                NormalizedPointSchema(x=0.9, y=0.55),
            ),
            exit_line=(
                NormalizedPointSchema(x=0.1, y=0.70),
                NormalizedPointSchema(x=0.9, y=0.70),
            ),
        ),
    )

    summary = run_video_pipeline(
        video_path=video_path,
        camera_config=config,
        detector=_SyntheticMovingVehicleDetector(),
        debug_output=debug_path,
        watermark="smartscales",
    )

    # 16 frames at 30 FPS -> stride 2 -> 8 frames processed deterministically.
    assert summary.frames_processed == 8
    assert summary.count_in == 1
    assert summary.count_out == 0
    assert len(summary.events) == 1
    assert debug_path.exists()
    assert debug_path.stat().st_size > 0
