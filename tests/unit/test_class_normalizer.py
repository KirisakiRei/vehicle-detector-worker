from __future__ import annotations

import pytest

from detector_worker.domain.types import GateType, VehicleType
from detector_worker.inference.class_normalizer import (
    COCO_CLASS_BUS,
    COCO_CLASS_CAR,
    COCO_CLASS_MOTORCYCLE,
    COCO_CLASS_PERSON,
    COCO_CLASS_TRUCK,
    allowed_coco_class_ids,
    normalize_coco_class_id,
    normalize_coco_class_name,
)


@pytest.mark.parametrize("gate_type", [GateType.FOUR_WHEELER, GateType.MOTORCYCLE, GateType.MIXED])
def test_person_is_always_dropped(gate_type: GateType) -> None:
    assert normalize_coco_class_id(COCO_CLASS_PERSON, gate_type) is None
    assert normalize_coco_class_name("person", gate_type) is None
    assert COCO_CLASS_PERSON not in allowed_coco_class_ids(gate_type)


@pytest.mark.parametrize("coco_id", [COCO_CLASS_CAR, COCO_CLASS_BUS, COCO_CLASS_TRUCK])
def test_four_wheeler_gate_merges_car_bus_truck(coco_id: int) -> None:
    assert normalize_coco_class_id(coco_id, GateType.FOUR_WHEELER) == VehicleType.FOUR_WHEELER


def test_four_wheeler_gate_drops_motorcycle() -> None:
    assert normalize_coco_class_id(COCO_CLASS_MOTORCYCLE, GateType.FOUR_WHEELER) is None


def test_motorcycle_gate_keeps_only_motorcycle() -> None:
    assert normalize_coco_class_id(COCO_CLASS_MOTORCYCLE, GateType.MOTORCYCLE) == (
        VehicleType.MOTORCYCLE
    )
    assert normalize_coco_class_id(COCO_CLASS_CAR, GateType.MOTORCYCLE) is None
    assert normalize_coco_class_id(COCO_CLASS_TRUCK, GateType.MOTORCYCLE) is None


def test_mixed_gate_normalizes_both_vehicle_types() -> None:
    assert normalize_coco_class_name("truck", GateType.MIXED) == VehicleType.FOUR_WHEELER
    assert normalize_coco_class_name("MOTORCYCLE", GateType.MIXED) == VehicleType.MOTORCYCLE
    assert normalize_coco_class_name("bicycle", GateType.MIXED) is None
