"""COCO 2017 class labels used by YOLO v3 (80 classes)."""

COCO_CLASSES = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "sofa", "pottedplant", "bed", "diningtable",
    "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

assert len(COCO_CLASSES) == 80, f"Expected 80 COCO classes, got {len(COCO_CLASSES)}"


def class_id_to_name(idx: int) -> str:
    """Return class name for a YOLO class id (0-79)."""
    if not 0 <= idx < len(COCO_CLASSES):
        raise ValueError(f"class id {idx} out of range 0..{len(COCO_CLASSES) - 1}")
    return COCO_CLASSES[idx]
