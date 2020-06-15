"""Initial YOLO v3 loader (v0.1) — June 2020."""
import cv2

WEIGHTS = "yolov3.weights"
CONFIG = "yolov3.cfg"

net = cv2.dnn.readNetFromDarknet(CONFIG, WEIGHTS)
print("YOLO v3 loaded successfully.")
