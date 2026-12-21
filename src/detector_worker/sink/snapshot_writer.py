"""Structured cropped vehicle snapshot writer (1 crossing event = 1 JPEG crop)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from detector_worker.domain.types import BoundingBox

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(value: str, fallback: str) -> str:
    cleaned = _SLUG_RE.sub("-", value.strip().lower()).strip("-")
    return cleaned[:64] if cleaned else fallback


def save_vehicle_snapshot(
    frame: npt.NDArray[np.uint8],
    bbox: BoundingBox,
    *,
    base_dir: Path,
    gate_name: str,
    event_id: str,
    track_id: int,
    lane_code: str | None,
    captured_at_utc: datetime,
    padding_ratio: float = 0.18,
    jpeg_quality: int = 82,
) -> str | None:
    """Crops the detected vehicle with padding and stores it in a dated gate hierarchy.

    Returns the POSIX relative path under `base_dir`:
    `{gate_slug}/{YYYY}/{MM}/{DD}/{HHMMSS}_{YYYYMMDD}_{lane}_t{track:03d}_{short_id}.jpg`
    """
    frame_h, frame_w = frame.shape[:2]
    if frame_h <= 0 or frame_w <= 0:
        return None

    box_w = max(1.0, bbox.x2 - bbox.x1)
    box_h = max(1.0, bbox.y2 - bbox.y1)
    pad_x = box_w * padding_ratio
    pad_y = box_h * padding_ratio

    x1 = max(0, min(frame_w - 1, int(round(bbox.x1 - pad_x))))
    y1 = max(0, min(frame_h - 1, int(round(bbox.y1 - pad_y))))
    x2 = max(x1 + 1, min(frame_w, int(round(bbox.x2 + pad_x))))
    y2 = max(y1 + 1, min(frame_h, int(round(bbox.y2 + pad_y))))

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    ts = captured_at_utc.astimezone(UTC)
    gate_slug = _slugify(gate_name, "gate")
    lane_slug = _slugify(lane_code or "vehicle", "vehicle")
    short_id = _slugify(event_id, "evt")[:8]
    filename = (
        f"{ts.strftime('%H%M%S')}_{ts.strftime('%Y%m%d')}_"
        f"{lane_slug}_t{track_id:03d}_{short_id}.jpg"
    )
    rel_path = Path(gate_slug) / ts.strftime("%Y") / ts.strftime("%m") / ts.strftime("%d") / filename
    abs_path = base_dir / rel_path
    abs_path.parent.mkdir(parents=True, exist_ok=True)

    ok = cv2.imwrite(
        str(abs_path),
        crop,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        return None
    return rel_path.as_posix()
