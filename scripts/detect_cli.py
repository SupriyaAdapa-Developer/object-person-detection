"""CLI: run detection on a single image and print JSON results.

Usage:
    python scripts/detect_cli.py path/to/image.jpg
    python scripts/detect_cli.py path/to/image.jpg --conf 0.3 --save out.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

# allow running from repo root without installing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector import YoloDetector, draw_detections


def main() -> int:
    p = argparse.ArgumentParser(description="YOLO v3 object detection")
    p.add_argument("image", help="path to input image")
    p.add_argument("--models-dir", default="models", help="dir containing yolov3.cfg + .weights")
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    p.add_argument("--nms", type=float, default=0.4, help="NMS IoU threshold")
    p.add_argument("--save", help="optional output path for annotated image")
    args = p.parse_args()

    det = YoloDetector.from_models_dir(
        args.models_dir, conf_threshold=args.conf, nms_threshold=args.nms,
    )
    image = cv2.imread(args.image)
    if image is None:
        print(f"error: could not read {args.image}", file=sys.stderr)
        return 1

    results = det.detect(image)
    print(json.dumps([d.as_dict() for d in results], indent=2))

    if args.save:
        annotated = draw_detections(image, results)
        cv2.imwrite(args.save, annotated)
        print(f"\nsaved annotated image to {args.save}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
