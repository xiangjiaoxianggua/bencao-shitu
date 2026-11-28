"""Local three-attribute ViT expert for tightly cropped/segmented tongue images."""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import ViTForImageClassification, ViTImageProcessor


LABELS = {"Crack": "裂纹", "Red-Dots": "红点", "Toothmark": "齿痕"}


def load_tongue(path: str | Path, device: str = "cpu"):
    """Load local safetensors. Returns Chinese labels and three independent logits."""
    model_dir = Path(path)
    processor = ViTImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = ViTForImageClassification.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True
    ).to(device).eval()
    original = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if set(original) != set(LABELS) or len(original) != len(LABELS):
        raise ValueError(f"Unexpected tongue checkpoint labels: {original}")
    names = [LABELS[label] for label in original]

    @torch.inference_mode()
    def predict(image: Image.Image):
        cropped = ImageOps.exif_transpose(image).convert("RGB")
        pixels = processor(images=cropped, return_tensors="pt").pixel_values.to(device)
        return names.copy(), model(pixel_values=pixels).logits[0].float()

    return predict
