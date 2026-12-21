from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from detector_worker.config.camera_schema import (
    CameraConfig,
    CountingZoneSchema,
    NormalizedPointSchema,
    load_cameras_config,
)
from detector_worker.config.settings import WorkerSettings
from detector_worker.domain.errors import ConfigurationError
from detector_worker.domain.types import GateType
from detector_worker.observability.logging import mask_rtsp_credentials


def test_load_example_cameras_yaml() -> None:
    example_path = Path(__file__).resolve().parents[2] / "configs" / "cameras.example.yaml"
    cfg = load_cameras_config(example_path)
    assert len(cfg.cameras) >= 2
    assert cfg.get_camera("cam-sample-road-r4").gate_type == GateType.FOUR_WHEELER


def test_rejects_out_of_range_normalized_point() -> None:
    with pytest.raises(ValidationError):
        NormalizedPointSchema(x=1.2, y=0.5)


def test_rejects_degenerate_virtual_line() -> None:
    with pytest.raises(ValidationError):
        CountingZoneSchema(
            entry_line=(
                NormalizedPointSchema(x=0.5, y=0.5),
                NormalizedPointSchema(x=0.5, y=0.5),
            ),
            exit_line=(
                NormalizedPointSchema(x=0.1, y=0.7),
                NormalizedPointSchema(x=0.9, y=0.7),
            ),
        )


def test_rejects_two_point_roi_polygon() -> None:
    with pytest.raises(ValidationError):
        CameraConfig(
            camera_id="cam-1",
            site_id="site-1",
            gate_type=GateType.FOUR_WHEELER,
            roi_polygon=[
                NormalizedPointSchema(x=0.1, y=0.1),
                NormalizedPointSchema(x=0.9, y=0.9),
            ],
            counting_zone=CountingZoneSchema(
                entry_line=(
                    NormalizedPointSchema(x=0.1, y=0.5),
                    NormalizedPointSchema(x=0.9, y=0.5),
                ),
                exit_line=(
                    NormalizedPointSchema(x=0.1, y=0.6),
                    NormalizedPointSchema(x=0.9, y=0.6),
                ),
            ),
        )


def test_missing_config_file_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_cameras_config(tmp_path / "missing.yaml")


def test_mask_rtsp_credentials_hides_username_and_password() -> None:
    masked = mask_rtsp_credentials("rtsp://admin:SuperSecret123@192.168.1.20:554/stream1")
    assert "admin" not in masked
    assert "SuperSecret123" not in masked
    assert masked == "rtsp://***:***@192.168.1.20:554/stream1"
    assert mask_rtsp_credentials("rtsp://mediamtx:8554/cam-1") == "rtsp://mediamtx:8554/cam-1"


def test_resolve_model_path_prefers_universal_for_all_gates(tmp_path: Path) -> None:
    universal = tmp_path / "yolo26s-gate-universal.pt"
    universal.write_bytes(b"weights")
    settings = WorkerSettings(
        detector_model_path="yolo26s.pt",
        detector_universal_model_path=str(universal),
    )

    for gate in (GateType.FOUR_WHEELER, GateType.MOTORCYCLE, GateType.MIXED, None):
        assert settings.resolve_model_path(gate) == str(universal)
    assert settings.resolve_model_path(GateType.MOTORCYCLE, "custom.pt") == "custom.pt"

    fallback = WorkerSettings(
        detector_model_path="yolo26s.pt",
        detector_universal_model_path=str(tmp_path / "missing.pt"),
    )
    assert fallback.resolve_model_path(GateType.MOTORCYCLE) == "yolo26s.pt"
