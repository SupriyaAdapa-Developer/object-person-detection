"""Misc helpers — image I/O, timing, model file checks."""
from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def stopwatch(label: str = "elapsed") -> Iterator[None]:
    t0 = time.perf_counter()
    yield
    print(f"[{label}] {(time.perf_counter() - t0) * 1000:.1f} ms")


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Stream a file through sha256 — used to verify YOLO weights are uncorrupted."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# Reference SHA256 for darknet's published yolov3.weights
YOLOV3_WEIGHTS_SHA256 = "523e4e69e1d015393a1b0a441cef1d9c7659e3eb2d7e15f793f060a21b32f297"


def verify_weights(weights_path: str | Path, expected_sha: str = YOLOV3_WEIGHTS_SHA256) -> bool:
    actual = file_sha256(weights_path)
    return actual == expected_sha
