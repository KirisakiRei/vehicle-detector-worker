"""Environment-backed runtime settings for detector_worker."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from detector_worker.domain.types import GateType


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    worker_id: str = Field(default="worker-local-01", min_length=1)
    worker_api_key: str = Field(default="")
    detector_model_path: str = Field(default="yolo26s.pt", min_length=1)
    detector_universal_model_path: str = Field(
        default="models/yolo26s-gate-universal.pt",
        min_length=1,
    )
    detector_device: str = Field(default="auto", min_length=1)
    detector_use_fp16: bool = Field(default=True)
    detector_img_size: int = Field(default=960, ge=320, le=1920)
    detector_max_batch_size: int = Field(default=8, ge=1, le=32)
    log_level: str = Field(default="INFO")

    def resolve_model_path(
        self,
        gate_type: GateType | None = None,
        explicit_model: str | None = None,
    ) -> str:
        _ = gate_type
        if explicit_model:
            return explicit_model
        if Path(self.detector_universal_model_path).exists():
            return self.detector_universal_model_path
        return self.detector_model_path
