"""YOLO v3 inference wrapper using OpenCV's DNN module.

Originally written for the JNTUK Bachelor's project (June 2020).
Refactored over the years — see CHANGELOG.md.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .coco_classes import COCO_CLASSES, class_id_to_name
from .postprocess import Detection, filter_predictions, non_max_suppression

logger = logging.getLogger(__name__)

DEFAULT_INPUT_SIZE = 416
WEIGHTS_FILENAME = "yolov3.weights"
CONFIG_FILENAME = "yolov3.cfg"


class YoloDetector:
    """Detects 80 COCO classes using YOLO v3 weights via OpenCV DNN.

    Example:
        >>> det = YoloDetector("models/yolov3.cfg", "models/yolov3.weights")
        >>> img = cv2.imread("examples/sample.jpg")
        >>> results = det.detect(img)
        >>> for r in results:
        ...     print(r.class_name, r.confidence, r.box)
    """

    def __init__(
        self,
        config_path: str | Path,
        weights_path: str | Path,
        input_size: int = DEFAULT_INPUT_SIZE,
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        use_cuda: bool = False,
    ) -> None:
        self.config_path = Path(config_path)
        self.weights_path = Path(weights_path)
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        if not self.config_path.exists():
            raise FileNotFoundError(f"YOLO config not found: {self.config_path}")
        if not self.weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")

        logger.info("Loading YOLO v3 from %s", self.weights_path)
        self.net = cv2.dnn.readNetFromDarknet(str(self.config_path), str(self.weights_path))

        if use_cuda:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            logger.info("CUDA backend enabled")
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        layer_names = self.net.getLayerNames()
        try:
            unconnected = self.net.getUnconnectedOutLayers().flatten()
        except AttributeError:
            unconnected = [i[0] for i in self.net.getUnconnectedOutLayers()]
        self.output_layers = [layer_names[i - 1] for i in unconnected]

    @classmethod
    def from_models_dir(cls, models_dir: str | Path = "models", **kwargs) -> "YoloDetector":
        models_dir = Path(models_dir)
        return cls(
            config_path=models_dir / CONFIG_FILENAME,
            weights_path=models_dir / WEIGHTS_FILENAME,
            **kwargs,
        )

    def detect(self, image: np.ndarray) -> List[Detection]:
        """Run detection on a BGR image array (as returned by cv2.imread).

        Returns a list of Detection dataclass instances, NMS-filtered.
        """
        if image is None or image.size == 0:
            raise ValueError("empty image passed to detect()")

        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image, 1 / 255.0, (self.input_size, self.input_size),
            swapRB=True, crop=False,
        )
        self.net.setInput(blob)

        t0 = time.perf_counter()
        layer_outputs = self.net.forward(self.output_layers)
        elapsed = time.perf_counter() - t0
        logger.debug("YOLO forward pass: %.3fs", elapsed)

        boxes, confidences, class_ids = filter_predictions(
            layer_outputs, image_w=w, image_h=h,
            conf_threshold=self.conf_threshold,
        )

        # Prefer cv2 NMS when available; fall back to pure-numpy implementation.
        try:
            indices = cv2.dnn.NMSBoxes(
                boxes, confidences, self.conf_threshold, self.nms_threshold,
            )
            if hasattr(indices, "flatten"):
                indices = indices.flatten().tolist()
            else:
                indices = [i[0] if isinstance(i, (list, tuple, np.ndarray)) else int(i)
                           for i in indices]
        except Exception:
            logger.warning("cv2.dnn.NMSBoxes failed, using numpy fallback")
            indices = non_max_suppression(
                boxes, confidences, self.conf_threshold, self.nms_threshold,
            )

        detections: List[Detection] = []
        for i in indices:
            x, y, bw, bh = boxes[i]
            detections.append(Detection(
                class_id=class_ids[i],
                class_name=class_id_to_name(class_ids[i]),
                confidence=confidences[i],
                box=(max(0, x), max(0, y), bw, bh),
            ))
        return detections

    def detect_file(self, image_path: str | Path) -> List[Detection]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"could not read image: {image_path}")
        return self.detect(image)


def draw_detections(
    image: np.ndarray,
    detections: List[Detection],
    color_map: Optional[dict] = None,
) -> np.ndarray:
    """Draw bounding boxes + labels on a copy of the image."""
    out = image.copy()
    rng = np.random.default_rng(42)
    color_map = color_map or {
        cls: tuple(int(c) for c in rng.integers(0, 255, 3))
        for cls in COCO_CLASSES
    }

    for det in detections:
        x, y, w, h = det.box
        color = color_map.get(det.class_name, (0, 255, 0))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x, y - th - 4), (x + tw + 4, y), color, -1)
        cv2.putText(out, label, (x + 2, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out
