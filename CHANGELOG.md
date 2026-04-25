# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.2.0] — 2026-04-25
### Changed
- Bumped OpenCV pin to `>=4.5,<5.0` so the OpenCV 5 RC doesn't break the build.
- Replaced legacy `np.random.RandomState` with `np.random.default_rng` in `draw_detections`.
- README rewritten with clearer deploy instructions for GitHub + Docker + Colab.

## [2.1.0] — 2025-11-10
### Added
- ONNX export helper (`scripts/export_onnx.py`) for deploying to edge devices.
- SHA256 verification of downloaded YOLO weights (`detector.utils.verify_weights`).

### Fixed
- `cv2.dnn.NMSBoxes` returning a 2D array on OpenCV 4.7+ no longer crashes the pipeline.

## [2.0.0] — 2024-06-15
### Added
- Type hints throughout, `Detection` dataclass, structured logging.
- `pytest` test suite with coverage on post-processing and class lookup.
- GitHub Actions CI matrix (Python 3.9 / 3.10 / 3.11).

### Changed
- **Breaking**: `detect()` now returns `List[Detection]` instead of a tuple of arrays.
- Refactored YOLO loader into `YoloDetector` class.

## [1.3.0] — 2023-09-20
### Added
- `scripts/detect_cli.py` — command-line interface for batch detection.
- Optional CUDA backend (`use_cuda=True`) for ~3× faster inference on GPU.

## [1.2.0] — 2022-05-08
### Changed
- Upgraded to OpenCV 4.5+ DNN module (was 4.1).
- Replaced manual NMS loop with `cv2.dnn.NMSBoxes` (with numpy fallback retained).

### Fixed
- Bounding box coordinates were occasionally negative for objects clipped at the image edge.

## [1.1.0] — 2021-03-12
### Added
- Flask web demo (`app/flask_app.py`) — upload an image, see annotated output.
- `Dockerfile` for reproducible deployment.

### Changed
- Switched from custom Tkinter UI (project demo) to a browser-based UI.

## [1.0.0] — 2020-11-15
### Added
- **Bachelor's project submission at JNTUK.**
- YOLO v3 inference via OpenCV DNN, 80 COCO classes.
- Confidence + NMS thresholds, bounding box drawing.
- Original Google Colab notebook (`notebooks/jntuk_demo.ipynb`).

## [0.1.0] — 2020-06-15
### Added
- Initial commit. Loads YOLO v3 darknet weights via OpenCV.
- Hardcoded inference on a single test image.
