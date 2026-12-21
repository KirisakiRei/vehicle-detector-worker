"""Lightweight GPU telemetry collector for worker heartbeats (zero extra dependencies)."""

from __future__ import annotations

import subprocess
from typing import Any


def collect_gpu_metrics(timeout_seconds: float = 1.5) -> dict[str, Any] | None:
    """Query primary NVIDIA GPU via nvidia-smi; return None cleanly when unavailable."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in first_line.split(",")]
    if len(parts) < 5:
        return None

    try:
        return {
            "gpu_name": parts[0],
            "gpu_util_pct": round(float(parts[1]), 1),
            "vram_used_mb": round(float(parts[2]), 1),
            "vram_total_mb": round(float(parts[3]), 1),
            "gpu_temp_c": round(float(parts[4]), 1),
        }
    except ValueError:
        return None
