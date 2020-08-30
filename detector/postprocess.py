"""Post-processing for YOLO v3 raw outputs.

Handles:
- Decoding bounding boxes from grid-cell offsets
- Filtering by objectness * class confidence
- Non-maximum suppression (NMS)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Detection:
    """A single object detection."""
    class_id: int
    class_name: str
    confidence: float
    box: Tuple[int, int, int, int]  # (x, y, w, h) in original image coords

    def as_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "box": list(self.box),
        }


def filter_predictions(
    layer_outputs: List[np.ndarray],
    image_w: int,
    image_h: int,
    conf_threshold: float = 0.5,
) -> Tuple[List[List[int]], List[float], List[int]]:
    """Filter YOLO raw output to candidate boxes above conf_threshold.

    Args:
        layer_outputs: list of (N, 85) arrays from each YOLO output layer.
        image_w, image_h: original image dimensions in pixels.
        conf_threshold: minimum class score to keep a box.

    Returns:
        (boxes, confidences, class_ids) where boxes are [x, y, w, h] (top-left).
    """
    boxes: List[List[int]] = []
    confidences: List[float] = []
    class_ids: List[int] = []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence < conf_threshold:
                continue

            cx, cy, w, h = detection[0:4]
            box_w = int(w * image_w)
            box_h = int(h * image_h)
            x = int(cx * image_w - box_w / 2)
            y = int(cy * image_h - box_h / 2)

            boxes.append([x, y, box_w, box_h])
            confidences.append(confidence)
            class_ids.append(class_id)

    return boxes, confidences, class_ids


def non_max_suppression(
    boxes: List[List[int]],
    confidences: List[float],
    score_threshold: float = 0.5,
    nms_threshold: float = 0.4,
) -> List[int]:
    """Greedy NMS — pure-numpy fallback if cv2.dnn.NMSBoxes is unavailable.

    Returns indices of boxes to keep.
    """
    if not boxes:
        return []

    arr = np.array(boxes, dtype=np.float32)
    x1 = arr[:, 0]
    y1 = arr[:, 1]
    x2 = arr[:, 0] + arr[:, 2]
    y2 = arr[:, 1] + arr[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.array(confidences).argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        if confidences[i] < score_threshold:
            break
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

        remaining = np.where(iou <= nms_threshold)[0]
        order = order[remaining + 1]

    return keep
