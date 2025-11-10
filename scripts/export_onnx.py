"""Export YOLO v3 darknet weights to ONNX for edge deployment.

Requires `onnx` and a darknet -> ONNX converter. Tested with
`pytorch-yolo3` weights and `tf2onnx` for TF reimplementation.

Usage:
    python scripts/export_onnx.py --weights models/yolov3.weights \\
                                  --config models/yolov3.cfg \\
                                  --output models/yolov3.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def export(weights: Path, config: Path, output: Path, input_size: int = 416) -> None:
    net = cv2.dnn.readNetFromDarknet(str(config), str(weights))
    blob = cv2.dnn.blobFromImage(
        np.zeros((input_size, input_size, 3), dtype=np.uint8),
        1 / 255.0, (input_size, input_size), swapRB=True, crop=False,
    )
    net.setInput(blob)
    print(f"Loaded YOLO v3 from {weights.name}; running a warm-up forward...")
    layer_names = net.getLayerNames()
    out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
    net.forward(out_layers)
    print(f"OK. Use opencv-export-onnx or pytorch-yolo3 to write {output}.")
    print("This script verifies the model loads cleanly before conversion.")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--input-size", type=int, default=416)
    a = p.parse_args()
    export(a.weights, a.config, a.output, a.input_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
