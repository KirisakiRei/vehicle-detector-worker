"""Multi-camera 24/7 batched GPU orchestrator with periodic heartbeat & dynamic camera discovery."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from detector_worker.capture.rtsp_reader import RtspFrameReader
from detector_worker.config.camera_schema import CameraConfig
from detector_worker.counter.line_counter import DoubleLineCounter
from detector_worker.counter.tracker import ByteTracker
from detector_worker.domain.types import CameraStatus, FramePacket
from detector_worker.observability.gpu_metrics import collect_gpu_metrics
from detector_worker.pipeline.video_runner import BatchDetector
from detector_worker.sink.base import EventSink
from detector_worker.sink.snapshot_writer import save_vehicle_snapshot

logger = logging.getLogger(__name__)


class LiveFrameReader(Protocol):
    @property
    def camera_id(self) -> str: ...

    @property
    def rtsp_url(self) -> str: ...

    def start(self) -> None: ...

    def stop(self, join_timeout: float = 5.0) -> None: ...

    def get_latest_frame(self, last_seen_seq: int) -> tuple[int, FramePacket | None]: ...

    def health_snapshot(
        self,
        now_monotonic: float | None = None,
    ) -> tuple[CameraStatus, datetime | None, int]: ...


class ControlPlaneClient(Protocol):
    def send_heartbeat(
        self,
        worker_id: str,
        cameras: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]: ...

    def fetch_camera_config(self, camera_id: str) -> CameraConfig: ...

    def close(self) -> None: ...


ReaderFactory = Callable[[CameraConfig], LiveFrameReader]
CameraFilter = Callable[[CameraConfig], bool]


def _default_reader_factory(config: CameraConfig) -> LiveFrameReader:
    source = config.rtsp_url or ""
    is_local_file = not source.lower().startswith("rtsp://")
    return RtspFrameReader(
        camera_id=config.camera_id,
        rtsp_url=source,
        loop_file_source=is_local_file,
    )


@dataclass
class _CameraRuntime:
    config: CameraConfig
    reader: LiveFrameReader
    tracker: ByteTracker
    counter: DoubleLineCounter
    last_seq: int = 0
    next_due_monotonic: float = 0.0
    frames_in_window: int = 0
    window_started_monotonic: float | None = None
    effective_fps: float = 0.0


class MultiCameraOrchestrator:
    """Runs N RTSP reader threads -> 1 batched GPU loop -> N isolated trackers & counters."""

    def __init__(
        self,
        worker_id: str,
        camera_configs: Sequence[CameraConfig],
        detector: BatchDetector,
        *,
        event_sink: EventSink | None = None,
        control_client: ControlPlaneClient | None = None,
        reader_factory: ReaderFactory = _default_reader_factory,
        heartbeat_interval_seconds: float = 30.0,
        metrics_log_interval_seconds: float = 60.0,
        auto_discover: bool = False,
        snapshots_dir: Path | None = None,
        max_batch_size: int = 8,
        camera_filter: CameraFilter | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")
        self._worker_id = worker_id
        self._detector = detector
        self._event_sink = event_sink
        self._control_client = control_client
        self._reader_factory = reader_factory
        self._heartbeat_interval = heartbeat_interval_seconds
        self._metrics_interval = metrics_log_interval_seconds
        self._auto_discover = auto_discover
        self._snapshots_dir = snapshots_dir
        self._max_batch_size = max_batch_size
        self._camera_filter = camera_filter
        self._last_batch_inference_ms: float = 0.0
        self._last_ready_count: int = 0

        self._stop_event = threading.Event()
        self._reload_queue: queue.Queue[CameraConfig] = queue.Queue()
        self._add_queue: queue.Queue[CameraConfig] = queue.Queue()
        self._remove_queue: queue.Queue[str] = queue.Queue()
        self._runtimes_lock = threading.Lock()
        self._heartbeat_thread: threading.Thread | None = None

        self._runtimes: dict[str, _CameraRuntime] = {}
        for cfg in camera_configs:
            if self._camera_filter is not None and not self._camera_filter(cfg):
                continue
            self._runtimes[cfg.camera_id] = self._build_runtime(cfg)

    def _build_runtime(self, cfg: CameraConfig) -> _CameraRuntime:
        return _CameraRuntime(
            config=cfg,
            reader=self._reader_factory(cfg),
            tracker=ByteTracker(
                frame_rate=cfg.target_fps,
                track_buffer_seconds=cfg.track_buffer_seconds,
                high_conf_threshold=cfg.confidence_threshold,
            ),
            counter=DoubleLineCounter(cfg),
        )

    def start_readers(self) -> None:
        with self._runtimes_lock:
            runtimes = list(self._runtimes.values())
        for runtime in runtimes:
            if runtime.config.rtsp_url:
                runtime.reader.start()

    def stop(self) -> None:
        self._stop_event.set()

    def queue_config_reload(self, updated_config: CameraConfig) -> None:
        self._reload_queue.put(updated_config)

    def queue_camera_add(self, camera_config: CameraConfig) -> None:
        self._add_queue.put(camera_config)

    def queue_camera_remove(self, camera_id: str) -> None:
        self._remove_queue.put(camera_id)

    def active_camera_ids(self) -> set[str]:
        with self._runtimes_lock:
            return set(self._runtimes.keys())

    def get_camera_counts(self, camera_id: str) -> tuple[int, int]:
        with self._runtimes_lock:
            runtime = self._runtimes[camera_id]
            return (runtime.counter.count_in, runtime.counter.count_out)

    def get_config_version(self, camera_id: str) -> int:
        with self._runtimes_lock:
            return self._runtimes[camera_id].config.config_version

    def process_once(self, now_monotonic: float | None = None) -> int:
        """Collect ready frames across all cameras and execute one batched inference pass."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        self._drain_config_reloads(now)

        ready: list[tuple[_CameraRuntime, FramePacket]] = []
        with self._runtimes_lock:
            runtimes = list(self._runtimes.values())

        for runtime in runtimes:
            if now < runtime.next_due_monotonic:
                continue

            seq, packet = runtime.reader.get_latest_frame(runtime.last_seq)
            if packet is None:
                continue

            runtime.last_seq = seq
            runtime.next_due_monotonic = now + (1.0 / runtime.config.target_fps)
            ready.append((runtime, packet))

        if not ready:
            return 0

        self._last_ready_count = len(ready)
        infer_started = time.monotonic()
        batch_detections: list[list[Any]] = []
        # Split large camera bursts into bounded GPU chunks to prevent CUDA OOM at 16-32 cameras.
        for start in range(0, len(ready), self._max_batch_size):
            chunk = ready[start : start + self._max_batch_size]
            batch_detections.extend(
                self._detector.predict_batch(
                    frames=[packet.frame for _, packet in chunk],
                    gate_types=[rt.config.gate_type for rt, _ in chunk],
                    confidence_thresholds=[rt.config.confidence_threshold for rt, _ in chunk],
                )
            )
        self._last_batch_inference_ms = (time.monotonic() - infer_started) * 1000.0

        for (runtime, packet), detections in zip(ready, batch_detections, strict=True):
            frame_height, frame_width = packet.frame.shape[:2]
            tracked = runtime.tracker.update(detections, frame_width, frame_height)
            events = runtime.counter.update(
                tracked_objects=tracked,
                now_monotonic=packet.timestamp_monotonic,
                captured_at_utc=packet.captured_at_utc,
            )

            if self._event_sink is not None and events:
                tracked_by_id = {obj.track_id: obj for obj in tracked}
                for event in events:
                    enriched = event
                    if self._snapshots_dir is not None:
                        matched = tracked_by_id.get(event.track_id)
                        if matched is not None:
                            snap_rel = save_vehicle_snapshot(
                                packet.frame,
                                matched.bbox,
                                base_dir=self._snapshots_dir,
                                gate_name=runtime.config.camera_id,
                                event_id=event.event_id,
                                track_id=event.track_id,
                                lane_code=event.lane_code or event.direction.value,
                                captured_at_utc=packet.captured_at_utc,
                            )
                            if snap_rel is not None:
                                enriched = replace(event, snapshot_path=snap_rel)
                    self._event_sink.publish(enriched)

            self._update_effective_fps(runtime, now)

        return len(ready)

    def run_forever(self) -> None:
        self._stop_event.clear()
        self.start_readers()

        if self._control_client is not None:
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name="worker-heartbeat-sync",
                daemon=True,
            )
            self._heartbeat_thread.start()

        last_metrics_log = time.monotonic()
        logger.info(
            "multi-camera orchestrator started",
            extra={
                "worker_id": self._worker_id,
                "camera_count": len(self._runtimes),
                "auto_discover": self._auto_discover,
            },
        )

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                processed = self.process_once(now)
                if (now - last_metrics_log) >= self._metrics_interval:
                    self._log_health_summary(now)
                    last_metrics_log = now
                if processed == 0:
                    self._stop_event.wait(timeout=0.01)
        finally:
            self._shutdown()

    def _drain_config_reloads(self, now: float) -> None:
        while True:
            try:
                camera_id = self._remove_queue.get_nowait()
            except queue.Empty:
                break
            self._apply_camera_remove(camera_id)

        while True:
            try:
                new_cfg = self._add_queue.get_nowait()
            except queue.Empty:
                break
            self._apply_camera_add(new_cfg, now)

        while True:
            try:
                updated_cfg = self._reload_queue.get_nowait()
            except queue.Empty:
                break
            self._apply_config_reload(updated_cfg, now)

    def _apply_camera_add(self, cfg: CameraConfig, now: float) -> None:
        with self._runtimes_lock:
            if cfg.camera_id in self._runtimes:
                return
            runtime = self._build_runtime(cfg)
            runtime.next_due_monotonic = now
            if cfg.rtsp_url:
                runtime.reader.start()
            self._runtimes[cfg.camera_id] = runtime

        logger.info(
            "camera auto-discovered and started",
            extra={
                "camera_id": cfg.camera_id,
                "config_version": cfg.config_version,
            },
        )

    def _apply_camera_remove(self, camera_id: str) -> None:
        with self._runtimes_lock:
            existing = self._runtimes.pop(camera_id, None)
        if existing is None:
            return
        existing.reader.stop()
        logger.info("camera removed and stopped", extra={"camera_id": camera_id})

    def _apply_config_reload(self, updated_cfg: CameraConfig, now: float) -> None:
        with self._runtimes_lock:
            existing = self._runtimes.get(updated_cfg.camera_id)
            if existing is None:
                return

            url_changed = (existing.config.rtsp_url or "") != (updated_cfg.rtsp_url or "")
            if url_changed:
                existing.reader.stop()
                next_reader = self._reader_factory(updated_cfg)
                if updated_cfg.rtsp_url:
                    next_reader.start()
            else:
                next_reader = existing.reader

            self._runtimes[updated_cfg.camera_id] = _CameraRuntime(
                config=updated_cfg,
                reader=next_reader,
                tracker=ByteTracker(
                    frame_rate=updated_cfg.target_fps,
                    track_buffer_seconds=updated_cfg.track_buffer_seconds,
                    high_conf_threshold=updated_cfg.confidence_threshold,
                ),
                counter=DoubleLineCounter(updated_cfg),
                last_seq=0 if url_changed else existing.last_seq,
                next_due_monotonic=now,
                window_started_monotonic=None,
            )

        logger.info(
            "camera config hot-reloaded",
            extra={
                "camera_id": updated_cfg.camera_id,
                "config_version": updated_cfg.config_version,
                "stream_restarted": url_changed,
            },
        )

    def sync_heartbeat_once(self) -> int:
        """Send one worker heartbeat, enqueue reloads, and optionally sync remote camera roster."""
        if self._control_client is None:
            return 0

        queued = 0
        if self._auto_discover and hasattr(self._control_client, "list_cameras"):
            queued += self._sync_camera_roster()

        payload_cameras = self._build_heartbeat_cameras()
        if not payload_cameras:
            return queued

        try:
            worker_metrics: dict[str, Any] = {
                "active_cameras": len(payload_cameras),
                "total_effective_fps": round(
                    sum(float(item.get("effective_fps", 0.0)) for item in payload_cameras), 2
                ),
            }
            gpu = collect_gpu_metrics()
            if gpu:
                worker_metrics.update(gpu)

            try:
                hints = self._control_client.send_heartbeat(
                    self._worker_id,
                    payload_cameras,
                    worker_metrics,  # type: ignore[call-arg]
                )
            except TypeError:
                hints = self._control_client.send_heartbeat(self._worker_id, payload_cameras)
            for hint in hints:
                if not hint.get("needs_reload"):
                    continue
                camera_id = str(hint.get("camera_id", ""))
                if not camera_id:
                    continue
                updated = self._control_client.fetch_camera_config(camera_id)
                self.queue_config_reload(updated)
                queued += 1
        except Exception as exc:
            logger.warning(
                "worker heartbeat failed",
                extra={"worker_id": self._worker_id, "error": str(exc)},
            )
        return queued

    def _sync_camera_roster(self) -> int:
        assert self._control_client is not None
        list_fn = getattr(self._control_client, "list_cameras", None)
        if list_fn is None:
            return 0

        changes = 0
        try:
            remote_cameras: list[CameraConfig] = list_fn()
        except Exception as exc:
            logger.warning(
                "camera roster discovery failed",
                extra={"worker_id": self._worker_id, "error": str(exc)},
            )
            return 0

        remote_by_id = {
            cam.camera_id: cam
            for cam in remote_cameras
            if self._camera_filter is None or self._camera_filter(cam)
        }
        with self._runtimes_lock:
            current_versions = {
                cid: rt.config.config_version for cid, rt in self._runtimes.items()
            }

        for cid, remote_cfg in remote_by_id.items():
            if cid not in current_versions:
                self.queue_camera_add(remote_cfg)
                changes += 1
            elif remote_cfg.config_version != current_versions[cid]:
                self.queue_config_reload(remote_cfg)
                changes += 1

        for cid in current_versions:
            if cid not in remote_by_id:
                self.queue_camera_remove(cid)
                changes += 1

        return changes

    def _heartbeat_loop(self) -> None:
        if self._control_client is None:
            return

        while not self._stop_event.is_set():
            self.sync_heartbeat_once()
            self._stop_event.wait(timeout=self._heartbeat_interval)

    def _build_heartbeat_cameras(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        items: list[dict[str, Any]] = []
        with self._runtimes_lock:
            for runtime in self._runtimes.values():
                status, last_frame_utc, reconnects = runtime.reader.health_snapshot(now)
                items.append(
                    {
                        "camera_id": runtime.config.camera_id,
                        "status": status.value,
                        "effective_fps": round(runtime.effective_fps, 2),
                        "config_version": runtime.config.config_version,
                        "last_frame_at": (
                            last_frame_utc.isoformat().replace("+00:00", "Z")
                            if last_frame_utc is not None
                            else None
                        ),
                        "reconnect_count": reconnects,
                    }
                )
        return items

    def _update_effective_fps(self, runtime: _CameraRuntime, now: float) -> None:
        if runtime.window_started_monotonic is None:
            runtime.window_started_monotonic = now
            runtime.frames_in_window = 1
            return

        runtime.frames_in_window += 1
        elapsed = now - runtime.window_started_monotonic
        if elapsed >= 5.0:
            runtime.effective_fps = runtime.frames_in_window / elapsed
            runtime.frames_in_window = 0
            runtime.window_started_monotonic = now

    def _log_health_summary(self, now: float) -> None:
        with self._runtimes_lock:
            runtimes = list(self._runtimes.values())
        logger.info(
            "worker health summary",
            extra={
                "worker_id": self._worker_id,
                "active_cameras": len(runtimes),
                "max_batch_size": self._max_batch_size,
                "last_ready_cameras": self._last_ready_count,
                "last_batch_inference_ms": round(self._last_batch_inference_ms, 2),
            },
        )
        for runtime in runtimes:
            status, _, reconnects = runtime.reader.health_snapshot(now)
            logger.info(
                "camera health summary",
                extra={
                    "camera_id": runtime.config.camera_id,
                    "status": status.value,
                    "effective_fps": round(runtime.effective_fps, 2),
                    "count_in": runtime.counter.count_in,
                    "count_out": runtime.counter.count_out,
                    "reconnect_count": reconnects,
                },
            )

    def _shutdown(self) -> None:
        self._stop_event.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=5.0)
        with self._runtimes_lock:
            runtimes = list(self._runtimes.values())
        for runtime in runtimes:
            runtime.reader.stop()
        if self._event_sink is not None:
            self._event_sink.flush(timeout_seconds=10.0)
            self._event_sink.close()
        if self._control_client is not None:
            self._control_client.close()
        logger.info("multi-camera orchestrator stopped", extra={"worker_id": self._worker_id})
