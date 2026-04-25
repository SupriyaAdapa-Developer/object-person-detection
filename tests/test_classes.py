"""Class-label sanity tests."""
import pytest

from detector.coco_classes import COCO_CLASSES, class_id_to_name


def test_coco_has_80_classes():
    assert len(COCO_CLASSES) == 80


def test_class_lookup_round_trip():
    for i, name in enumerate(COCO_CLASSES):
        assert class_id_to_name(i) == name


def test_invalid_class_id_raises():
    with pytest.raises(ValueError):
        class_id_to_name(80)
    with pytest.raises(ValueError):
        class_id_to_name(-1)


def test_first_and_last_class():
    assert COCO_CLASSES[0] == "person"
    assert COCO_CLASSES[-1] == "toothbrush"
