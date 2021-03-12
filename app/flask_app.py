"""Flask web demo — upload an image, see detections rendered.

Run:
    python -m app.flask_app
Then open http://localhost:5000
"""
from __future__ import annotations

import io
import logging
import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from detector import YoloDetector, draw_detections

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_detector: YoloDetector | None = None


def get_detector() -> YoloDetector:
    global _detector
    if _detector is None:
        logger.info("Initializing YOLO detector from %s", MODELS_DIR)
        _detector = YoloDetector.from_models_dir(MODELS_DIR)
    return _detector


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "no 'image' file in request"}), 400

    f = request.files["image"]
    data = f.read()
    if not data:
        return jsonify({"error": "empty upload"}), 400

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400

    detections = get_detector().detect(img)
    annotated = draw_detections(img, detections)

    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return jsonify({"error": "encode failed"}), 500

    if request.args.get("format") == "json":
        return jsonify({"detections": [d.as_dict() for d in detections]})
    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("DEBUG") == "1")
