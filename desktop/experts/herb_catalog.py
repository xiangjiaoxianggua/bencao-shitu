"""Material naming with independently sourced NB-TCM-CHM Dataset 2 references."""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


@lru_cache(maxsize=2)
def load_dino(model_dir, device="cpu"):
    from transformers import Dinov2Model
    return Dinov2Model.from_pretrained(model_dir, local_files_only=True).to(device).eval()


@torch.inference_mode()
def encode(images, model_dir, device="cpu"):
    means = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    images = [np.asarray(im.convert("RGB").resize((224,224), Image.Resampling.BICUBIC), dtype=np.float32) for im in images]
    batch = np.stack(images)
    pixels = torch.from_numpy(np.ascontiguousarray(((batch / 255 - means) / std).transpose(0,3,1,2)))
    hidden = load_dino(model_dir, device)(pixel_values=pixels.to(device)).last_hidden_state.float()
    pooled = torch.cat((F.normalize(hidden[:,0], dim=1), F.normalize(hidden[:,1:].mean(1), dim=1)), dim=1)
    return F.normalize(pooled, dim=1).cpu().numpy()


def align(labels, probs, lookup):
    output = np.zeros(len(lookup), dtype=np.float32)
    for label, p in zip(labels, probs):
        for suffix in ("切片", "饮片", "切段", "切块", "片", "段", "块", "条"):
            if label.endswith(suffix) and label[:-len(suffix)] in lookup:
                label = label[:-len(suffix)]
                break
        if label in lookup:
            output[lookup[label]] += p
    return output


def combine(names, owners, similarities, text, old_prior, pharmacy_prior):
    best = np.full(len(names), -1., dtype=np.float32)
    np.maximum.at(best, owners, similarities)
    supported = best > .62
    scores = 45 * np.maximum(best - .62, 0) + text - text.max() + 9 * old_prior + 6 * pharmacy_prior
    return scores, bool(supported[int(scores.argmax())])


def load_catalog_material(path, device="cpu"):
    from .fruit import load_fruit
    from .fruit_text import load_pharmacy_guard, load_text_classifier
    from .material_gate import load_material_classifier
    path = Path(path)
    fruit = path.parent / "fruit"
    standard = load_material_classifier(path, device)
    pharmacy = load_pharmacy_guard(fruit, load_fruit(fruit, device))
    text_classifier = load_text_classifier(fruit.resolve(), str(device), path.resolve(), 782)
    names = json.loads((path / "names782.json").read_text("utf8"))
    lookup = {name:i for i, name in enumerate(names)}
    with np.load(path / "nb_pharmacy.npz", allow_pickle=False) as data:
        samples = data["features"].astype(np.float32)
        owners = np.array([lookup[n] for n in data["labels"].tolist()])
    @torch.inference_mode()
    def classify(image):
        labels, logits = standard(image)
        if len(labels) == 20:  # Preserve unanimous, high-confidence region observations.
            return labels, logits
        feature = encode([image], path / "dinov2", device)[0]
        sim = samples @ feature
        if float(sim.max()) <= .62:
            return labels, logits
        old_prior = align(labels, logits.float().softmax(0).cpu().numpy(), lookup)
        ph = np.zeros(len(names), dtype=np.float32)
        pharmacy_reading = pharmacy(image)
        if pharmacy_reading is not None:
            fl, fs = pharmacy_reading
            ph = align(fl, fs.float().softmax(0).cpu().numpy(), lookup)
        _, text = text_classifier(image)
        scores, supported = combine(names, owners, sim, text.float().cpu().numpy(), old_prior, ph)
        if not supported:
            return labels, logits
        return names.copy(), torch.from_numpy(scores).to(device)
    return classify
