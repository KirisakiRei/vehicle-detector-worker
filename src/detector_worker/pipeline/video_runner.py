"""Offline deterministic video pipeline runner for calibration, Video Lab, and evaluation."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from detector_worker.capture.video_reader import DeterministicVideoReader
from detector_worker.config.camera_schema import CameraConfig
from detector_worker.counter.geometry import point_in_polygon
from detector_worker.counter.line_counter import DoubleLineCounter
from detector_worker.counter.tracker import ByteTracker
from detector_worker.domain.types import (
    CountingSummary,
    CrossingEvent,
    Detection,
    GateType,
    TrackedObject,
)
from detector_worker.sink.base import EventSink
from detector_worker.sink.debug_annotator import DebugVideoAnnotator
from detector_worker.sink.snapshot_writer import save_vehicle_snapshot

logger = logging.getLogger(__name__)


class BatchDetector(Protocol):
    def predict_batch(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        gate_types: Sequence[GateType],
        confidence_thresholds: Sequence[float],
    ) -> list[list[Detection]]: ...


class ObjectTracker(Protocol):
    def update(
        self,
        detections: Sequence[Detection],
        frame_width: int,
        frame_height: int,
    ) -> list[TrackedObject]: ...


def _write_progress(
    progress_output: Path | None,
    *,
    frames_processed: int,
    total_frames: int,
    count_in: int,
    count_out: int,
    counts_by_lane: dict[str, int],
    status: str = "running",
) -> None:
    if progress_output is None:
        return
    pct = min(100.0, (frames_processed / max(1, total_frames)) * 100.0)
    if status == "completed":
        pct = 100.0
    payload = {
        "status": status,
        "frames_processed": frames_processed,
        "total_frames": total_frames,
        "percent": round(pct, 1),
        "count_in": count_in,
        "count_out": count_out,
        "counts_by_lane": counts_by_lane,
    }
    progress_output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload)
    tmp_path = progress_output.with_suffix(".tmp")
    attempts = 10 if status == "completed" else 5

    # On Windows, concurrent readers (Go polling progress.json) can briefly lock the target
    # path and raise WinError 5 on replace; retry briefly and never crash the GPU run.
    for attempt in range(attempts):
        try:
            tmp_path.write_text(serialized, encoding="utf-8")
            tmp_path.replace(progress_output)
            return
        except PermissionError:
            if attempt + 1 < attempts:
                time.sleep(0.015 * (attempt + 1))

    try:
        progress_output.write_text(serialized, encoding="utf-8")
    except OSError as exc:
        logger.debug("skipped locked progress update (%s): %s", status, exc)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def run_video_pipeline(
    video_path: Path,
    camera_config: CameraConfig,
    detector: BatchDetector,
    *,
    debug_output: Path | None = None,
    watermark: str | None = None,
    event_sink: EventSink | None = None,
    max_frames: int | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    snapshots_dir: Path | None = None,
    gate_name: str | None = None,
    progress_output: Path | None = None,
    tracker: ObjectTracker | None = None,
) -> CountingSummary:
    reader = DeterministicVideoReader(
        video_path=video_path,
        camera_id=camera_config.camera_id,
        target_fps=camera_config.target_fps,
        max_frames=max_frames,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )
    meta = reader.metadata
    effective_fps = reader.effective_fps
    expected_total = reader.expected_processed_frames
    roi_points = camera_config.roi_points()

    active_tracker: ObjectTracker = tracker or ByteTracker(
        frame_rate=effective_fps,
        track_buffer_seconds=camera_config.track_buffer_seconds,
        high_conf_threshold=camera_config.confidence_threshold,
    )
    counter = DoubleLineCounter(camera_config)

    annotator: DebugVideoAnnotator | None = None
    if debug_output is not None:
        annotator = DebugVideoAnnotator(
            output_path=debug_output,
            camera_config=camera_config,
            frame_width=meta.width,
            frame_height=meta.height,
            fps=effective_fps,
            watermark=watermark,
        )

    all_events: list[CrossingEvent] = []
    frames_processed = 0
    started_at = time.monotonic()
    snapshot_gate = gate_name or camera_config.camera_id

    logger.info(
        "video processing started",
        extra={
            "camera_id": camera_config.camera_id,
            "source_path": str(video_path),
            "resolution": f"{meta.width}x{meta.height}",
            "source_fps": round(meta.source_fps, 2),
            "effective_fps": round(effective_fps, 2),
            "frame_stride": reader.frame_stride,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
        },
    )

    _write_progress(
        progress_output,
        frames_processed=0,
        total_frames=expected_total,
        count_in=0,
        count_out=0,
        counts_by_lane=dict(counter.counts_by_lane),
        status="running",
    )

    try:
        for packet in reader.frames():
            detections = detector.predict_batch(
                frames=[packet.frame],
                gate_types=[camera_config.gate_type],
                confidence_thresholds=[camera_config.confidence_threshold],
            )[0]

            # Track full-frame detections so tracks warm up before IN 1 and survive ROI edges;
            # ROI gating is enforced boundary-safely inside DoubleLineCounter.
            tracked_objects = active_tracker.update(
                detections=detections,
                frame_width=meta.width,
                frame_height=meta.height,
            )
            raw_events = counter.update(
                tracked_objects=tracked_objects,
                now_monotonic=packet.timestamp_monotonic,
                captured_at_utc=packet.captured_at_utc,
            )

            if raw_events:
                tracked_by_id = {obj.track_id: obj for obj in tracked_objects}
                for event in raw_events:
                    snap_rel: str | None = event.snapshot_path
                    if snapshots_dir is not None:
                        matched = tracked_by_id.get(event.track_id)
                        if matched is not None:
                            snap_rel = save_vehicle_snapshot(
                                packet.frame,
                                matched.bbox,
                                base_dir=snapshots_dir,
                                gate_name=snapshot_gate,
                                event_id=event.event_id,
                                track_id=event.track_id,
                                lane_code=event.lane_code or event.direction.value,
                                captured_at_utc=packet.captured_at_utc,
                            )
                    enriched = replace(
                        event,
                        snapshot_path=snap_rel,
                        video_timestamp_seconds=packet.timestamp_monotonic,
                    )
                    all_events.append(enriched)
                    if event_sink is not None:
                        event_sink.publish(enriched)

            if annotator is not None:
                visible_objects = (
                    [obj for obj in tracked_objects if point_in_polygon(obj.anchor, roi_points)]
                    if roi_points
                    else tracked_objects
                )
                annotator.write_frame(
                    frame=packet.frame,
                    tracked_objects=visible_objects,
                    count_in=counter.count_in,
                    count_out=counter.count_out,
                    frame_index=packet.frame_index,
                    counts_by_lane=counter.counts_by_lane,
                    events=raw_events,
                )

            frames_processed += 1
            if frames_processed % 10 == 0 or raw_events:
                _write_progress(
                    progress_output,
                    frames_processed=frames_processed,
                    total_frames=max(expected_total, frames_processed),
                    count_in=counter.count_in,
                    count_out=counter.count_out,
                    counts_by_lane=dict(counter.counts_by_lane),
                    status="running",
                )
    finally:
        reader.close()
        if annotator is not None:
            annotator.close()

    _write_progress(
        progress_output,
        frames_processed=frames_processed,
        total_frames=max(frames_processed, 1),
        count_in=counter.count_in,
        count_out=counter.count_out,
        counts_by_lane=dict(counter.counts_by_lane),
        status="completed",
    )

    elapsed_sec = max(1e-6, time.monotonic() - started_at)
    logger.info(
        "video processing completed",
        extra={
            "camera_id": camera_config.camera_id,
            "frames_processed": frames_processed,
            "processing_fps": round(frames_processed / elapsed_sec, 2),
            "count_in": counter.count_in,
            "count_out": counter.count_out,
            "counts_by_lane": counter.counts_by_lane,
        },
    )

    return CountingSummary(
        camera_id=camera_config.camera_id,
        frames_processed=frames_processed,
        count_in=counter.count_in,
        count_out=counter.count_out,
        counts_by_vehicle_type=counter.counts_by_vehicle_type,
        events=tuple(all_events),
        counts_by_lane=dict(counter.counts_by_lane),
    )
