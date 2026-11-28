"""Prepare pinned local files for the selected desktop experts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ASSETS = json.loads((HERE / "assets.json").read_text("utf-8"))
EXPERTS = ("herb163", "tcmp", "tongue", "detection", "fruit", "acupoint", "ocr")


def files_for(experts):
    groups = {"qwen", *experts}
    files = {key for key in ASSETS if key.split("/")[0] in groups}
    files.add("router.pt")
    if "detection" in groups:
        files.add("herb163/model.onnx")
    if "herb163" in groups:
        files.update(("detection/region_head.npz", "fruit/vision.safetensors", "fruit/fruit.npz",
                      "fruit/calibration.json", "fruit/pharmacy_range.npz"))
    if "fruit" in groups:
        files.update(("herb163/nb_pharmacy.npz", "herb163/dinov2/config.json",
                      "herb163/dinov2/model.safetensors"))
    return sorted(files)


def matches(path, item, *, hash_file):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    if hash_file:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]
    return True


def install(key, root, cache, offline):
    item = ASSETS[key]
    target = root / key
    if matches(target, item, hash_file=True):
        return
    if item.get("generated_by") == "prepare_fruit_vision" and not (cache and (cache / key).is_file()):
        from prepare_fruit_vision import prepare
        raw = cache / "fruit" / "chinese_clip_iic.bin" if cache else None
        prepare(target, checkpoint=raw if raw and raw.is_file() else None, offline=offline)
        return
    if item.get("generated_by") == "prepare_fruit_vision":
        source = (cache / key).open("rb")
    elif "url" not in item:
        source = (HERE / "parameters" / key).open("rb")
    elif cache and (cache / key).is_file():
        source = (cache / key).open("rb")
    elif offline:
        raise FileNotFoundError(f"Missing verified local asset: {key}")
    else:
        print(f"Downloading {key} ({item['bytes']:,} bytes)", flush=True)
        source = urlopen(item["url"], timeout=120)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = None
    try:
        with source, NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            partial = Path(temp.name)
            shutil.copyfileobj(source, temp, length=1024 * 1024)
        if not matches(partial, item, hash_file=True):
            raise ValueError(f"Size or SHA-256 differs from the pinned release: {key}")
        partial.replace(target)
    finally:
        if partial:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE / "work" / "weights")
    parser.add_argument("--experts", choices=EXPERTS, nargs="+", default=EXPERTS)
    parser.add_argument("--cache", type=Path, help="Reuse original downloads laid out as in assets.json")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for key in files_for(args.experts):
        install(key, args.weights, args.cache, args.offline)
    print("Verified assets in", args.weights.resolve())


if __name__ == "__main__":
    main()
