"""COCO class filtering and domain normalization applied BEFORE ByteTrack."""

from __future__ import annotations

from detector_worker.domain.types import GateType, VehicleType

COCO_CLASS_PERSON = 0
COCO_CLASS_CAR = 2
COCO_CLASS_MOTORCYCLE = 3
COCO_CLASS_BUS = 5
COCO_CLASS_TRUCK = 7

FOUR_WHEELER_COCO_IDS = frozenset({COCO_CLASS_CAR, COCO_CLASS_BUS, COCO_CLASS_TRUCK})
FOUR_WHEELER_COCO_NAMES = frozenset({"car", "bus", "truck", "four_wheeler"})


def allowed_coco_class_ids(gate_type: GateType) -> list[int]:
    """Return COCO class IDs permitted for YOLO pre-filtering (person is always excluded)."""
    if gate_type == GateType.FOUR_WHEELER:
        return [COCO_CLASS_CAR, COCO_CLASS_BUS, COCO_CLASS_TRUCK]

    if gate_type == GateType.MOTORCYCLE:
        return [COCO_CLASS_MOTORCYCLE]

    return [COCO_CLASS_CAR, COCO_CLASS_MOTORCYCLE, COCO_CLASS_BUS, COCO_CLASS_TRUCK]


def normalize_coco_class_id(class_id: int, gate_type: GateType) -> VehicleType | None:
    if class_id == COCO_CLASS_PERSON:
        return None

    if class_id in FOUR_WHEELER_COCO_IDS:
        if gate_type == GateType.MOTORCYCLE:
            return None
        return VehicleType.FOUR_WHEELER

    if class_id == COCO_CLASS_MOTORCYCLE:
        if gate_type == GateType.FOUR_WHEELER:
            return None
        return VehicleType.MOTORCYCLE

    return None


def normalize_coco_class_name(raw_class_name: str, gate_type: GateType) -> VehicleType | None:
    class_name = raw_class_name.strip().lower()
    if class_name == "person":
        return None

    if class_name in FOUR_WHEELER_COCO_NAMES:
        if gate_type == GateType.MOTORCYCLE:
            return None
        return VehicleType.FOUR_WHEELER

    if class_name == "motorcycle":
        if gate_type == GateType.FOUR_WHEELER:
            return None
        return VehicleType.MOTORCYCLE

    return None
