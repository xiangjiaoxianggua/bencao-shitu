"""Regenerate the reference bank using only documented pharmacy photographs."""
import argparse
import hashlib
import json
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
import torch

from experts.herb_catalog import encode


def read_reference(row, photos):
    file = photos / (row["id"] + ".jpg")
    if not file.is_file():
        file = photos / row["filename"]
    data = file.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest == row["original_sha256"]:
        with Image.open(BytesIO(data)) as src:
            resized = ImageOps.exif_transpose(src).convert("RGB")
            resized.thumbnail((256, 256), Image.Resampling.LANCZOS)
            encoded = BytesIO()
            resized.save(encoded, format="JPEG", quality=92)
            data = encoded.getvalue()
            digest = hashlib.sha256(data).hexdigest()
    if digest != row["thumbnail_sha256"]:
        raise ValueError(f"Unexpected photograph or thumbnail for {row['id']}")
    with Image.open(BytesIO(data)) as src:
        return src.convert("RGB")


def build(manifest, photos, encoder, output):
    rows = json.loads(manifest.read_text("utf8"))["members"]
    features = []
    for start in range(0, len(rows), 4):
        images = [read_reference(row, photos) for row in rows[start:start+4]]
        features.append(encode(images, encoder).astype(np.float16))
    np.savez_compressed(output, features=np.concatenate(features), labels=[r["name"] for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "photos", "encoder", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    build(args.manifest, args.photos, args.encoder, args.output)
