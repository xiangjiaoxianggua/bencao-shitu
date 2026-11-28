"""Neutral-background material naming with the frozen 20-class region head."""
from pathlib import Path

import numpy as np
import torch

from .herb163 import load_herb163
from .regions import RegionEncoder, proposals, region_view


def load_region_consensus(path, encoder=None):
    """Return mean region probabilities only when all regions agree at >=0.80."""
    root = Path(path)
    if encoder is None:
        encoder = RegionEncoder(root / "herb163" / "model.onnx")
    with np.load(root / "detection" / "region_head.npz", allow_pickle=False) as head:
        names = head["names"].tolist()
        coef, bias = head["coef"], head["bias"]

    def classify(image):
        boxes = proposals(image)
        if not boxes:
            return None
        features = np.stack([encoder(region_view(image, box)) for box in boxes])
        logits = features @ coef.T + bias
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        winners = probs.argmax(axis=1)
        if np.any(winners != winners[0]) or probs.max(axis=1).min() < 0.80:
            return None
        return names.copy(), torch.from_numpy(np.log(probs.mean(axis=0).clip(min=1e-30)))

    return classify


def load_material_classifier(path, device="cpu"):
    root = Path(path)
    fallback = load_herb163(root, device)
    if not (root.parent / "detection" / "region_head.npz").is_file():
        return fallback
    consensus = load_region_consensus(root.parent)

    def classify(image):
        result = consensus(image)
        if result is None:
            return fallback(image)
        names, scores = result
        return names, scores.to(device)

    return classify
