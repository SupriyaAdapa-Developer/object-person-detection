# Object & Person Detection

JNTUK Bachelor's final-year project. Detects 80 COCO classes using YOLO v3.

## Setup

```bash
pip install opencv-python numpy
bash scripts/download_weights.sh
```

## Run

```python
from detector import YoloDetector
det = YoloDetector("models/yolov3.cfg", "models/yolov3.weights")
results = det.detect_file("examples/sample.jpg")
for r in results:
    print(r)
```

Original Colab notebook in `notebooks/jntuk_demo.ipynb`.
