"""Batch accuracy evaluator comparing detector counts against ground-truth counts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from detector_worker.config.camera_schema import load_cameras_config
from detector_worker.config.settings import WorkerSettings
from detector_worker.inference.yolo_engine import YoloDetectionEngine
from detector_worker.observability.logging import configure_logging
from detector_worker.pipeline.video_runner import run_video_pipeline


class EvalCaseSchema(BaseModel):
    name: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    video_path: Path
    expected_in: int = Field(ge=0)
    expected_out: int = Field(ge=0)


class EvalManifestSchema(BaseModel):
    cameras_config: Path
    cases: list[EvalCaseSchema] = Field(min_length=1)


def compute_accuracy_percent(expected: int, actual: int) -> float:
    if expected == 0:
        return 100.0 if actual == 0 else 0.0
    error = abs(actual - expected)
    return max(0.0, (1.0 - (error / expected)) * 100.0)


def _resolve_relative(base_dir: Path, raw_path: Path) -> Path:
    if raw_path.is_absolute():
        return raw_path
    return (base_dir / raw_path).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate vehicle counting accuracy on MP4 files")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to eval manifest YAML")
    parser.add_argument("--model", type=str, default=None, help="Override YOLO model path")
    parser.add_argument("--device", type=str, default=None, help="Override inference device")
    parser.add_argument("--debug-dir", type=Path, default=None, help="Optional annotated MP4 dir")
    args = parser.parse_args(argv)

    settings = WorkerSettings()
    configure_logging(settings.log_level)

    manifest_path = args.manifest.resolve()
    raw_manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest = EvalManifestSchema.model_validate(raw_manifest)
    manifest_dir = manifest_path.parent

    cameras_cfg_path = _resolve_relative(manifest_dir, manifest.cameras_config)
    cameras_cfg = load_cameras_config(cameras_cfg_path)

    engine = YoloDetectionEngine(
        model_path=args.model or settings.detector_model_path,
        device=args.device or settings.detector_device,
        use_fp16=settings.detector_use_fp16,
        img_size=settings.detector_img_size,
    )
    engine.warmup()

    total_expected = 0
    total_abs_error = 0

    header = f"{'CASE':<28} {'EXP_IN':>6} {'ACT_IN':>6} {'EXP_OUT':>7} {'ACT_OUT':>7} {'ACC%':>7}"
    print(header)
    print("-" * len(header))

    for case in manifest.cases:
        camera = cameras_cfg.get_camera(case.camera_id)
        video_path = _resolve_relative(manifest_dir, case.video_path)
        debug_output = (args.debug_dir / f"{case.name}_debug.mp4") if args.debug_dir else None

        summary = run_video_pipeline(
            video_path=video_path,
            camera_config=camera,
            detector=engine,
            debug_output=debug_output,
        )

        case_expected = case.expected_in + case.expected_out
        case_abs_error = abs(summary.count_in - case.expected_in) + abs(
            summary.count_out - case.expected_out
        )
        case_acc = compute_accuracy_percent(case_expected, case_expected - case_abs_error)

        total_expected += case_expected
        total_abs_error += case_abs_error

        print(
            f"{case.name:<28} {case.expected_in:>6} {summary.count_in:>6} "
            f"{case.expected_out:>7} {summary.count_out:>7} {case_acc:>6.1f}%"
        )

    overall_acc = compute_accuracy_percent(total_expected, total_expected - total_abs_error)
    print("-" * len(header))
    print(f"OVERALL ACCURACY: {overall_acc:.1f}% (total_abs_error={total_abs_error})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
