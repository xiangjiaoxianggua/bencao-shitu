"""Colour and texture inference for the NB-TCM-CHM pharmacy classifier."""
from pathlib import Path

import numpy as np
from PIL import ImageOps


def features(image):
    import cv2
    rgb = np.asarray(ImageOps.fit(image.convert("RGB"), (128, 128)))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    center = gray[1:-1, 1:-1]
    ring = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    bits = np.stack([gray[y:y+126, x:x+126] >= center for y, x in ring])
    # Rotation-invariant uniform local binary patterns (0..8, non-uniform = 9).
    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    lbp = np.where(transitions <= 2, bits.sum(0), 9)
    feat = []
    for lo, hi in [(0, 126), (20, 106), (40, 86)]:
        for layer, bins, high in [(lab[:, :, c], 24, 256) for c in range(3)] + [(lbp, 10, 10)]:
            hist = np.histogram(layer[lo:hi, lo:hi], bins=bins, range=(0, high))[0]
            feat.extend(np.sqrt(hist / hist.sum()))
    return np.asarray(feat, dtype=np.float32)


def load_fruit(path, device="cpu"):
    import torch
    with np.load(Path(path) / "fruit.npz") as model:
        names = model["names"].tolist()
        mean, std, weight, bias = (model[k] for k in ("mean", "std", "weight", "bias"))
    def predict(image):
        logits = weight @ ((features(image) - mean) / std) + bias
        return names, torch.from_numpy(logits).to(device)
    return predict
