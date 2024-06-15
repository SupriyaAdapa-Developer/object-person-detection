"""Object & Person Detection — YOLO v3 wrapper.

JNTUK Bachelor's project (2020), maintained through 2026.
"""
from .coco_classes import COCO_CLASSES, class_id_to_name
from .postprocess import Detection, filter_predictions, non_max_suppression
from .yolo_detector import YoloDetector, draw_detections

__version__ = "2.2.0"
__all__ = [
    "COCO_CLASSES",
    "class_id_to_name",
    "Detection",
    "filter_predictions",
    "non_max_suppression",
    "YoloDetector",
    "draw_detections",
]
