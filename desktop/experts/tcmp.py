"""TCMP-300 ResNet-50 plant classifier published by the dataset authors."""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms


def load_tcmp(path, device="cpu"):
    """Load pinned local weights and return a PIL -> (ordered names, logits) callable."""
    root = Path(path)
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    if len(labels) != 300:
        raise ValueError("TCMP-300 requires the original 300 ordered plant names")
    model = models.resnet50(weights=None, num_classes=len(labels))
    state = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    model.to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    @torch.inference_mode()
    def predict(image: Image.Image):
        tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        return labels.copy(), model(tensor)[0].float()

    return predict
