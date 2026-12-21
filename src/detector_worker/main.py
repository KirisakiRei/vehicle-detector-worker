"""CLI entrypoint for detector_worker (offline MP4 evaluation and 24/7 multi-camera RTSP)."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

from detector_worker.capture.video_reader import probe_video_metadata
from detector_worker.config.camera_schema import CameraConfig, load_cameras_config
from detector_worker.config.settings import WorkerSettings
from detector_worker.domain.errors import ConfigurationError, DetectorError
from detector_worker.domain.types import GateType
from detector_worker.inference.yolo_engine import YoloDetectionEngine
from detector_worker.observability.logging import configure_logging
from detector_worker.pipeline.orchestrator import MultiCameraOrchestrator
from detector_worker.pipeline.video_runner import run_video_pipeline
from detector_worker.sink.http_sink import BackendApiClient, HttpBackendSink

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detector-worker",
        description="Vehicle detection and virtual double-line counting worker",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = subparsers.add_parser(
        "inspect-video",
        help="Print video resolution, FPS, frame count, and duration",
    )
    inspect_cmd.add_argument("--source", type=Path, required=True, help="Path to .mp4 file")

    video_cmd = subparsers.add_parser(
        "run-video",
        help="Run deterministic counting on a local .mp4 file",
    )
    video_cmd.add_argument("--config", type=Path, required=True, help="Path to cameras YAML")
    video_cmd.add_argument("--camera-id", type=str, required=True, help="Camera ID from YAML")
    video_cmd.add_argument("--source", type=Path, required=True, help="Path to .mp4 file")
    video_cmd.add_argument("--model", type=str, default=None, help="Override YOLO model path")
    video_cmd.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (auto/cuda:0/cpu)",
    )
    video_cmd.add_argument("--debug-output", type=Path, default=None, help="Annotated .mp4 output")
    video_cmd.add_argument("--watermark", type=str, default=None, help="HUD watermark text")
    video_cmd.add_argument("--events-output", type=Path, default=None, help="Events JSON output")
    video_cmd.add_argument(
        "--backend-url",
        type=str,
        default=None,
        help="Optional HTTP backend base URL to stream events via SQLite outbox",
    )
    video_cmd.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional worker API key sent via X-Worker-Key header",
    )
    video_cmd.add_argument(
        "--outbox-path",
        type=Path,
        default=Path("data/outbox/events.sqlite"),
        help="SQLite outbox path when --backend-url is enabled",
    )
    video_cmd.add_argument("--max-frames", type=int, default=None, help="Limit processed frames")
    video_cmd.add_argument("--start-sec", type=float, default=None, help="Optional trim start in seconds")
    video_cmd.add_argument("--end-sec", type=float, default=None, help="Optional trim end in seconds")
    video_cmd.add_argument(
        "--snapshots-dir",
        type=Path,
        default=None,
        help="Directory to save 1:1 cropped vehicle JPEG snapshots",
    )
    video_cmd.add_argument(
        "--gate-name",
        type=str,
        default=None,
        help="Gate folder label for saved snapshots (defaults to camera_id)",
    )
    video_cmd.add_argument(
        "--progress-output",
        type=Path,
        default=None,
        help="Optional JSON file updated periodically with live processing progress",
    )

    rtsp_cmd = subparsers.add_parser(
        "run-rtsp",
        help="Run 24/7 multi-camera RTSP batched inference worker",
    )
    rtsp_cmd.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional fallback cameras YAML (not required when --backend-url is set)",
    )
    rtsp_cmd.add_argument("--worker-id", type=str, default=None, help="Override worker ID")
    rtsp_cmd.add_argument("--model", type=str, default=None, help="Override YOLO model path")
    rtsp_cmd.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (auto/cuda:0/cpu)",
    )
    rtsp_cmd.add_argument(
        "--backend-url",
        type=str,
        default=None,
        help="HTTP backend base URL for events, heartbeat, and automatic camera discovery",
    )
    rtsp_cmd.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional worker API key sent via X-Worker-Key header",
    )
    rtsp_cmd.add_argument(
        "--outbox-path",
        type=Path,
        default=Path("data/outbox/events.sqlite"),
        help="SQLite outbox path for resilient event delivery",
    )
    rtsp_cmd.add_argument(
        "--heartbeat-interval",
        type=float,
        default=30.0,
        help="Heartbeat & camera roster sync interval in seconds",
    )
    rtsp_cmd.add_argument(
        "--snapshots-dir",
        type=Path,
        default=None,
        help="Optional directory to save 1:1 cropped vehicle snapshots for live RTSP events",
    )
    rtsp_cmd.add_argument(
        "--gate-type",
        type=str,
        choices=[g.value for g in GateType],
        default=None,
        help="Optional filter: only run cameras matching this gate_type (ideal for 32-cam split)",
    )
    rtsp_cmd.add_argument(
        "--site-id",
        type=str,
        default=None,
        help="Optional filter: only run cameras belonging to this site_id",
    )
    rtsp_cmd.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="Optional deterministic shard index (0-based) for multi-worker scaling",
    )
    rtsp_cmd.add_argument(
        "--shard-total",
        type=int,
        default=None,
        help="Optional total worker shards (>=1); must be paired with --shard-index",
    )
    rtsp_cmd.add_argument(
        "--max-batch-size",
        type=int,
        default=None,
        help="Maximum frames per GPU predict_batch call (default from DETECTOR_MAX_BATCH_SIZE)",
    )
    return parser


def build_camera_filter(
    *,
    worker_id: str,
    gate_type: GateType | None = None,
    site_id: str | None = None,
    shard_index: int | None = None,
    shard_total: int | None = None,
) -> Callable[[CameraConfig], bool]:
    """Build deterministic camera ownership filter preventing cross-worker double-counting."""
    if (shard_index is None) != (shard_total is None):
        raise ConfigurationError("--shard-index and --shard-total must be provided together")
    if shard_index is not None and shard_total is not None:
        if shard_total < 1 or not (0 <= shard_index < shard_total):
            raise ConfigurationError(
                f"invalid shard configuration: index={shard_index}, total={shard_total}"
            )

    def _matches(cfg: CameraConfig) -> bool:
        assigned = cfg.assigned_worker.strip()
        if assigned and assigned != worker_id:
            return False
        if gate_type is not None and cfg.gate_type != gate_type:
            return False
        if site_id is not None and cfg.site_id != site_id:
            return False
        if shard_index is not None and shard_total is not None and not assigned:
            bucket = zlib.crc32(cfg.camera_id.encode("utf-8")) % shard_total
            if bucket != shard_index:
                return False
        return True

    return _matches


def _handle_inspect_video(source: Path) -> int:
    meta = probe_video_metadata(source)
    duration_seconds = meta.total_frames / meta.source_fps if meta.source_fps > 0 else 0.0
    print(
        json.dumps(
            {
                "source_path": meta.source_path,
                "width": meta.width,
                "height": meta.height,
                "source_fps": round(meta.source_fps, 3),
                "total_frames": meta.total_frames,
                "duration_seconds": round(duration_seconds, 2),
            },
            indent=2,
        )
    )
    return 0


def _handle_run_video(args: argparse.Namespace, settings: WorkerSettings) -> int:
    cameras_cfg = load_cameras_config(args.config)
    camera = cameras_cfg.get_camera(args.camera_id)

    engine = YoloDetectionEngine(
        model_path=settings.resolve_model_path(camera.gate_type, args.model),
        device=args.device or settings.detector_device,
        use_fp16=settings.detector_use_fp16,
        img_size=settings.detector_img_size,
    )
    engine.warmup()

    api_key = args.api_key or settings.worker_api_key or None
    sink: HttpBackendSink | None = None
    if args.backend_url:
        sink = HttpBackendSink(
            backend_base_url=args.backend_url,
            outbox_path=args.outbox_path,
            api_key=api_key,
        )

    try:
        summary = run_video_pipeline(
            video_path=args.source,
            camera_config=camera,
            detector=engine,
            debug_output=args.debug_output,
            watermark=args.watermark,
            event_sink=sink,
            max_frames=args.max_frames,
            start_seconds=args.start_sec,
            end_seconds=args.end_sec,
            snapshots_dir=args.snapshots_dir,
            gate_name=args.gate_name,
            progress_output=args.progress_output,
        )
        if sink is not None:
            sink.flush(timeout_seconds=15.0)
    finally:
        if sink is not None:
            sink.close()

    if args.events_output is not None:
        args.events_output.parent.mkdir(parents=True, exist_ok=True)
        payload = [event.to_payload() for event in summary.events]
        args.events_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "camera_id": summary.camera_id,
                "frames_processed": summary.frames_processed,
                "count_in": summary.count_in,
                "count_out": summary.count_out,
                "counts_by_vehicle_type": summary.counts_by_vehicle_type,
                "counts_by_lane": summary.counts_by_lane,
                "total_events": len(summary.events),
            },
            indent=2,
        )
    )
    return 0


def _handle_run_rtsp(args: argparse.Namespace, settings: WorkerSettings) -> int:
    if not args.backend_url and args.config is None:
        raise ConfigurationError("provide either --backend-url or --config for run-rtsp")

    sink: HttpBackendSink | None = None
    control_client: BackendApiClient | None = None
    initial_cameras: list[CameraConfig] = []

    api_key = args.api_key or settings.worker_api_key or None
    if args.backend_url:
        sink = HttpBackendSink(
            backend_base_url=args.backend_url,
            outbox_path=args.outbox_path,
            api_key=api_key,
        )
        control_client = BackendApiClient(backend_base_url=args.backend_url, api_key=api_key)
        try:
            initial_cameras = control_client.list_cameras()
        except Exception as exc:
            logger.warning(
                "initial backend camera discovery failed; falling back to local config",
                extra={"error": str(exc)},
            )

    if not initial_cameras and args.config is not None:
        initial_cameras = list(load_cameras_config(args.config).cameras)

    worker_id = args.worker_id or settings.worker_id
    requested_gate = GateType(args.gate_type) if args.gate_type else None
    camera_filter = build_camera_filter(
        worker_id=worker_id,
        gate_type=requested_gate,
        site_id=args.site_id,
        shard_index=args.shard_index,
        shard_total=args.shard_total,
    )
    max_batch_size = args.max_batch_size or settings.detector_max_batch_size

    filtered_initial = [c for c in initial_cameras if camera_filter(c)]
    rtsp_gate_type = (
        requested_gate
        if requested_gate is not None
        else (
            GateType.MOTORCYCLE
            if filtered_initial
            and all(c.gate_type == GateType.MOTORCYCLE for c in filtered_initial)
            else None
        )
    )
    engine = YoloDetectionEngine(
        model_path=settings.resolve_model_path(rtsp_gate_type, args.model),
        device=args.device or settings.detector_device,
        use_fp16=settings.detector_use_fp16,
        img_size=settings.detector_img_size,
    )
    engine.warmup()

    orchestrator = MultiCameraOrchestrator(
        worker_id=worker_id,
        camera_configs=filtered_initial,
        detector=engine,
        event_sink=sink,
        control_client=control_client,
        heartbeat_interval_seconds=args.heartbeat_interval,
        auto_discover=control_client is not None,
        snapshots_dir=args.snapshots_dir,
        max_batch_size=max_batch_size,
        camera_filter=camera_filter,
    )

    def _request_stop(_signum: int, _frame: object) -> None:
        orchestrator.stop()

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    orchestrator.run_forever()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    settings = WorkerSettings()
    configure_logging(settings.log_level)
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect-video":
            return _handle_inspect_video(args.source)
        if args.command == "run-video":
            return _handle_run_video(args, settings)
        if args.command == "run-rtsp":
            return _handle_run_rtsp(args, settings)
    except DetectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
