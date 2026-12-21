"""YOLO26 object detection engine with CUDA FP16 support and pre-tracking class normalization."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from detector_worker.domain.errors import InferenceError
from detector_worker.domain.types import BoundingBox, Detection, GateType
from detector_worker.inference.class_normalizer import (
    allowed_coco_class_ids,
    normalize_coco_class_id,
    normalize_coco_class_name,
)

logger = logging.getLogger(__name__)


class YoloDetectionEngine:
    """Wraps Ultralytics YOLO for batched detection and domain class normalization."""

    def __init__(
        self,
        model_path: str = "yolo26s.pt",
        *,
        device: str = "auto",
        use_fp16: bool = True,
        img_size: int = 640,
    ) -> None:
        self._model_path = model_path
        self._img_size = img_size

        try:
            import torch
            import ultralytics.cfg as ultralytics_cfg
            from ultralytics.models.yolo import YOLO
        except ImportError as exc:
            raise InferenceError(
                "ultralytics and torch must be installed to run YoloDetectionEngine"
            ) from exc

        self._device = self._resolve_device(device, torch.cuda.is_available())
        self._is_tensorrt = model_path.strip().lower().endswith(".engine")
        self._use_fp16 = bool(use_fp16 and self._device.startswith("cuda"))
        if self._is_tensorrt:
            # TensorRT engines bake precision into the compiled plan; avoid redundant kwargs.
            self._precision_kwargs: dict[str, Any] = {}
        else:
            default_cfg: dict[str, Any] = getattr(ultralytics_cfg, "DEFAULT_CFG_DICT", {})
            self._precision_kwargs = (
                {"quantize": "fp16" if self._use_fp16 else None}
                if "quantize" in default_cfg
                else {"half": self._use_fp16}
            )

        try:
            self._model: Any = YOLO(model_path)
        except Exception as exc:
            raise InferenceError(f"failed to load YOLO model '{model_path}': {exc}") from exc

        raw_names = getattr(self._model, "names", None)
        self._model_names: dict[int, str] = (
            {int(k): str(v) for k, v in raw_names.items()}
            if isinstance(raw_names, dict)
            else {}
        )

        logger.info(
            "detector model loaded",
            extra={
                "model_path": self._model_path,
                "device": self._device,
                "use_fp16": self._use_fp16,
                "img_size": self._img_size,
            },
        )

    @property
    def device(self) -> str:
        return self._device

    @property
    def use_fp16(self) -> bool:
        return self._use_fp16

    def warmup(self) -> None:
        dummy = np.zeros((self._img_size, self._img_size, 3), dtype=np.uint8)
        self._model.predict(
            source=[dummy],
            device=self._device,
            imgsz=self._img_size,
            verbose=False,
            **self._precision_kwargs,
        )
        logger.info("detector warmup completed", extra={"device": self._device})

    def predict_batch(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        gate_types: Sequence[GateType],
        confidence_thresholds: Sequence[float],
        *,
        low_conf_threshold: float = 0.10,
    ) -> list[list[Detection]]:
        if not frames:
            return []

        if len(frames) != len(gate_types) or len(frames) != len(confidence_thresholds):
            raise ValueError("frames, gate_types, and confidence_thresholds must align in length")

        union_classes = sorted(
            {cls_id for gate in gate_types for cls_id in self._allowed_class_ids(gate)}
        )
        if not union_classes:
            return [[] for _ in frames]
        # Keep low-confidence detections down to low_conf_threshold so ByteTrack Stage 2
        # can preserve active tracks during brief occlusions without spawning new tracks.
        min_conf = min(min(confidence_thresholds), low_conf_threshold)

        results = self._model.predict(
            source=list(frames),
            device=self._device,
            imgsz=self._img_size,
            conf=min_conf,
            classes=union_classes,
            verbose=False,
            **self._precision_kwargs,
        )

        batch_detections: list[list[Detection]] = []
        for result, gate_type, threshold in zip(
            results,
            gate_types,
            confidence_thresholds,
            strict=True,
        ):
            effective_floor = min(threshold, low_conf_threshold)
            batch_detections.append(
                self._extract_normalized_detections(
                    result,
                    gate_type,
                    effective_floor,
                    model_names=self._model_names,
                )
            )
        return batch_detections

    def _allowed_class_ids(self, gate_type: GateType) -> list[int]:
        if not self._model_names:
            return allowed_coco_class_ids(gate_type)
        return [
            cls_id
            for cls_id, cls_name in self._model_names.items()
            if normalize_coco_class_name(cls_name, gate_type) is not None
        ]

    @staticmethod
    def _extract_normalized_detections(
        result: object,
        gate_type: GateType,
        confidence_threshold: float,
        *,
        model_names: dict[int, str] | None = None,
    ) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy()

        detections: list[Detection] = []
        for coords, conf_val, cls_val in zip(xyxy_arr, conf_arr, cls_arr, strict=True):
            confidence = float(conf_val)
            if confidence < confidence_threshold:
                continue

            cls_id = int(cls_val)
            if model_names and cls_id in model_names:
                vehicle_type = normalize_coco_class_name(model_names[cls_id], gate_type)
            else:
                vehicle_type = normalize_coco_class_id(cls_id, gate_type)
            if vehicle_type is None:
                continue

            detections.append(
                Detection(
                    bbox=BoundingBox(
                        x1=float(coords[0]),
                        y1=float(coords[1]),
                        x2=float(coords[2]),
                        y2=float(coords[3]),
                    ),
                    vehicle_type=vehicle_type,
                    confidence=confidence,
                )
            )

        return detections

    @staticmethod
    def _resolve_device(requested_device: str, cuda_available: bool) -> str:
        normalized = requested_device.strip().lower()
        if normalized == "auto":
            return "cuda:0" if cuda_available else "cpu"
        if normalized.startswith("cuda") and not cuda_available:
            logger.warning(
                "cuda requested but unavailable, falling back to cpu",
                extra={"requested_device": requested_device},
            )
            return "cpu"
        return requested_device
