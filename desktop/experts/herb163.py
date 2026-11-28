"""163-class Chinese medicinal material classifier published by mengze666."""

import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from PIL import Image


def load_herb163(path, device="cpu"):
    """Run OpenCV DNN on CPU and return ordered labels and pre-softmax logits."""
    root = Path(path)
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    if len(labels) != 163:
        raise ValueError("Expected 163 names in the upstream class order")
    net = cv2.dnn.readNetFromONNX(np.fromfile(root / "model.onnx", dtype=np.uint8))
    layer = "onnx_node!p2o.Add.32"  # The final affine sum, immediately before Softmax.
    if net.getLayerId(layer) < 0:
        raise ValueError("Pinned Herb163 ONNX graph or a compatible OpenCV version required")
    lock = Lock()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def predict(image: Image.Image):
        rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        scale = 224 / min(height, width)
        resized = cv2.resize(rgb, (round(width * scale), round(height * scale)))
        top, left = ((n - 224) // 2 for n in resized.shape[:2])
        crop = resized[top:top + 224, left:left + 224].astype(np.float32) / 255
        batch = np.ascontiguousarray(((crop - mean) / std).transpose(2, 0, 1)[None])
        with lock:
            net.setInput(batch)
            logits = net.forward(layer).reshape(-1).copy()
        if len(logits) != len(labels):
            raise ValueError("Herb163 output width differs from its label count")
        return labels.copy(), torch.from_numpy(logits).to(device)

    return predict
