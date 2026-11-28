"""Pharmacy-range routing and 118-name Chinese-CLIP text classification."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


@lru_cache(maxsize=2)
def load_image_encoder(path, device="cpu"):
    import torch
    from safetensors.torch import load_file
    from torch.nn import functional as F
    from transformers import ChineseCLIPVisionConfig, ChineseCLIPVisionModel

    path = Path(path)
    clip_mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    clip_std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    net = None
    projection = None

    @torch.inference_mode()
    def predict(image):
        nonlocal net, projection
        if net is None:
            tensors = load_file(str(path / "vision.safetensors"))
            projection = tensors.pop("projection").float().to(device)
            candidate = ChineseCLIPVisionModel(ChineseCLIPVisionConfig(patch_size=16))
            candidate.load_state_dict(tensors, strict=True)
            net = candidate.eval().to(device)
        rgb = image.convert("RGB").resize((224,224), Image.Resampling.BICUBIC)
        pixels = (np.asarray(rgb, dtype=np.float32) / 255.0 - clip_mean) / clip_std
        x = torch.from_numpy(pixels.transpose(2,0,1).copy()).unsqueeze(0).to(device)
        visual = F.normalize(F.linear(net(pixel_values=x).pooler_output, projection), dim=-1)
        return visual
    return predict


@lru_cache(maxsize=4)
def load_text_classifier(path, device="cpu", text_path=None, width=118):
    import torch
    path = Path(path)
    table = Path(text_path) if text_path is not None else path
    encode = load_image_encoder(path.resolve(), str(device))
    with np.load(table / f"text{width}.npz", allow_pickle=False) as source:
        text = torch.from_numpy(source["text"].astype(np.float32)).to(device)
        scale = float(source["logit_scale"])
    names = json.loads((table / f"names{width}.json").read_text("utf8"))

    def classify(image):
        return names, (scale * encode(image) @ text.T).flatten()
    return classify


def load_pharmacy_guard(path, pharmacy):
    from experts.fruit import features
    path = Path(path)
    with np.load(path / "pharmacy_range.npz", allow_pickle=False) as guard:
        centers, radii, guard_names = guard["centers"], guard["radii"], guard["names"].tolist()
    temperature = float(json.loads((path / "calibration.json").read_text("utf8"))["temperature"])

    def predict(image, reading=None):
        names, logits = pharmacy(image) if reading is None else reading
        best = int(logits.argmax())
        if list(names) != guard_names:
            raise ValueError("Pharmacy guard class order differs from the 20-class expert")
        confidence = float((logits / temperature).softmax(0)[best])
        if confidence >= .90 and np.linalg.norm(features(image) - centers[best]) <= radii[best]:
            return names, logits
        return None
    return predict


def load_expanded_fruit(path, pharmacy, device="cpu"):
    from .herb_catalog import encode
    herb = Path(path).parent / "herb163"
    with np.load(herb / "nb_pharmacy.npz", allow_pickle=False) as data:
        references = data["features"].astype(np.float32)
        owners = data["labels"].tolist()
    gate = load_pharmacy_guard(path, pharmacy)
    expanded = load_text_classifier(Path(path).resolve(), str(device))

    def predict(image):
        original = pharmacy(image)
        if gate(image, original) is not None:
            return original
        prediction = expanded(image)
        pharmacy_name = original[0][int(original[1].argmax())]
        if prediction[0][int(prediction[1].argmax())] == pharmacy_name:
            return prediction
        visual = encode([image], herb / "dinov2", device)[0]
        similarity = references @ visual
        nearest = int(similarity.argmax())
        if similarity[nearest] >= .85 and owners[nearest] == pharmacy_name:
            return original
        return prediction
    predict.expanded = expanded
    return predict


def load_fruit_system(path, device="cpu"):
    """Load the 20-class pharmacy expert and the gated 118-name text classifier."""
    from experts.fruit import load_fruit
    return load_expanded_fruit(path, load_fruit(path, device=device), device=device)
