#!/usr/bin/env bash
# Download YOLO v3 weights and config from the official Darknet release.
# Usage: bash scripts/download_weights.sh
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-models}"
mkdir -p "$MODELS_DIR"

WEIGHTS_URL="https://pjreddie.com/media/files/yolov3.weights"
CONFIG_URL="https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"

echo "Downloading YOLO v3 weights to $MODELS_DIR/yolov3.weights ..."
curl -L --fail --progress-bar -o "$MODELS_DIR/yolov3.weights" "$WEIGHTS_URL"

echo "Downloading YOLO v3 config to $MODELS_DIR/yolov3.cfg ..."
curl -L --fail --progress-bar -o "$MODELS_DIR/yolov3.cfg" "$CONFIG_URL"

echo "Done. Weights are ~248 MB. Verify SHA256:"
echo "  python -c 'from detector.utils import verify_weights; print(verify_weights(\"$MODELS_DIR/yolov3.weights\"))'"
