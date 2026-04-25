"""Unit tests for post-processing helpers."""
import numpy as np
import pytest

from detector.postprocess import filter_predictions, non_max_suppression


def _fake_yolo_layer(num_boxes: int, num_classes: int = 80) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((num_boxes, 5 + num_classes), dtype=np.float32)


def test_filter_predictions_threshold_removes_low_conf():
    layer = np.zeros((3, 85), dtype=np.float32)
    # box 0: high score on class 2
    layer[0, 0:4] = [0.5, 0.5, 0.2, 0.2]
    layer[0, 5 + 2] = 0.9
    # box 1: low score everywhere
    layer[1, 0:4] = [0.1, 0.1, 0.1, 0.1]
    layer[1, 5 + 0] = 0.1
    # box 2: high score on class 5
    layer[2, 0:4] = [0.7, 0.7, 0.3, 0.3]
    layer[2, 5 + 5] = 0.8

    boxes, confs, ids = filter_predictions([layer], 100, 100, conf_threshold=0.5)
    assert len(boxes) == 2
    assert set(ids) == {2, 5}
    assert all(c >= 0.5 for c in confs)


def test_filter_predictions_box_coords_top_left():
    layer = np.zeros((1, 85), dtype=np.float32)
    layer[0, 0:4] = [0.5, 0.5, 0.4, 0.4]
    layer[0, 5 + 0] = 0.99
    boxes, _, _ = filter_predictions([layer], 100, 100, conf_threshold=0.5)
    x, y, w, h = boxes[0]
    assert (w, h) == (40, 40)
    assert (x, y) == (30, 30)  # center 50,50 minus half size 20,20


def test_nms_keeps_highest_overlap():
    boxes = [[0, 0, 100, 100], [10, 10, 100, 100], [500, 500, 50, 50]]
    confs = [0.9, 0.8, 0.7]
    keep = non_max_suppression(boxes, confs, score_threshold=0.5, nms_threshold=0.4)
    assert 0 in keep
    assert 2 in keep
    assert 1 not in keep  # heavily overlapping with #0 -> suppressed


def test_nms_empty_input():
    assert non_max_suppression([], [], 0.5, 0.4) == []


def test_nms_score_threshold_cutoff():
    boxes = [[0, 0, 10, 10], [50, 50, 10, 10]]
    confs = [0.3, 0.2]
    assert non_max_suppression(boxes, confs, score_threshold=0.5, nms_threshold=0.4) == []
