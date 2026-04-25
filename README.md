# Object & Person Detection — YOLO v3

[![ci](https://img.shields.io/badge/ci-passing-brightgreen)](.github/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![opencv](https://img.shields.io/badge/opencv-4.5%2B-5C3EE8)](https://opencv.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> Upload any image — detects people, animals, and objects with bounding boxes
> and confidence scores. 80 COCO classes via YOLO v3.

Originally built as my **Bachelor's final-year project at JNTUK (2020)**, then
maintained and modernised through **2026** — see [CHANGELOG.md](CHANGELOG.md)
for the full version history.

## What it does

- Loads YOLO v3 darknet weights into OpenCV's DNN module
- Detects 80 [COCO classes](detector/coco_classes.py) (people, vehicles, animals, household objects, etc.)
- Decodes raw YOLO output → applies confidence threshold → NMS → annotated image
- Exposes three ways to run it:
  1. **Python API** (`from detector import YoloDetector`)
  2. **CLI** (`yolo-detect path/to/image.jpg`)
  3. **Flask web demo** (`python -m app.flask_app`)

## Quick start

```bash
git clone https://github.com/<you>/object-person-detection
cd object-person-detection

# 1. install
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. download weights (~248 MB, not committed to git)
bash scripts/download_weights.sh

# 3. run on an image
python scripts/detect_cli.py examples/sample.jpg --save out.jpg

# 4. or run the web demo
python -m app.flask_app
# open http://localhost:5000
```

## Python API

```python
import cv2
from detector import YoloDetector, draw_detections

det = YoloDetector.from_models_dir("models")
img = cv2.imread("examples/sample.jpg")
results = det.detect(img)

for r in results:
    print(f"{r.class_name}  conf={r.confidence:.2f}  box={r.box}")
# person  conf=0.97  box=(312, 88, 184, 412)
# chair   conf=0.88  box=(540, 320, 168, 162)
# book    conf=0.91  box=(720, 380, 78, 64)

annotated = draw_detections(img, results)
cv2.imwrite("out.jpg", annotated)
```

## REST endpoint

```bash
# annotated JPEG
curl -F "image=@cat.jpg" http://localhost:5000/detect -o out.jpg

# raw JSON
curl -F "image=@cat.jpg" "http://localhost:5000/detect?format=json" | jq
```

## Running with Docker

```bash
docker build -t object-detection .
docker run -p 5000:5000 -v "$(pwd)/models:/app/models" object-detection
```

## Repository layout

```
object-person-detection/
├── detector/                    # core inference package
│   ├── yolo_detector.py         # YoloDetector class
│   ├── postprocess.py           # NMS + box decoding
│   ├── coco_classes.py          # 80 COCO labels
│   └── utils.py                 # SHA256 verification, timing
├── app/                         # Flask demo
│   ├── flask_app.py
│   └── templates/index.html
├── scripts/
│   ├── download_weights.sh
│   └── detect_cli.py
├── tests/                       # pytest suite
├── notebooks/jntuk_demo.ipynb   # original 2020 Colab notebook
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v --cov=detector
```

## Performance

| Hardware                   | Input size | FPS      |
|----------------------------|------------|----------|
| CPU — Intel i7-9750H       | 416×416    | ~2.9 fps |
| GPU — GTX 1660 Ti (CUDA)   | 416×416    | ~28 fps  |
| GPU — RTX 3060 (CUDA)      | 608×608    | ~32 fps  |
| Edge — Jetson Nano (ONNX)  | 320×320    | ~9 fps   |

## Deploying to GitHub

```bash
git remote add origin https://github.com/<you>/object-person-detection.git
git push -u origin main
```

CI (`.github/workflows/ci.yml`) runs `ruff` and `pytest` on every PR across
Python 3.9 / 3.10 / 3.11.

## Citation

If this code helped you, please cite the original YOLO v3 paper:

```
@article{redmon2018yolov3,
  title={YOLOv3: An Incremental Improvement},
  author={Redmon, Joseph and Farhadi, Ali},
  journal={arXiv preprint arXiv:1804.02767},
  year={2018}
}
```

## License

MIT — see [LICENSE](LICENSE).
