"""Run the trained Qwen3.5-0.8B router and locally installed experts."""
import argparse
import json
import os
from pathlib import Path

from prepare import ASSETS, EXPERTS, HERE, files_for, matches


def installed(weights, expert):
    return all(matches(weights / key, ASSETS[key], hash_file=False)
               for key in files_for([expert]) if not key.startswith("qwen/") and key != "router.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--weights", type=Path, default=HERE / "work" / "weights")
    parser.add_argument("--list-experts", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--budget", type=float)
    parser.add_argument("--strategy", choices=("adaptive", "typed_rescue", "fixed1", "fixed2"), default="adaptive")
    parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default="cpu")
    parser.add_argument("--plugin", action="append", type=Path, default=[])
    parser.add_argument("--disable", action="append", default=[])
    args = parser.parse_args()
    if not args.list_experts and (not args.image or not args.question):
        parser.error("Provide an image and a Chinese question")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    from runtime import AdaptiveVisionModel
    model = AdaptiveVisionModel(args.device, weights=args.weights, plugins=args.plugin)
    for expert in EXPERTS:
        if not installed(args.weights, expert):
            model.registry.disable(expert)
    for expert in args.disable:
        model.registry.disable(expert)
    enabled = {s.id for s in model.registry.specs(enabled_only=True)}
    if args.list_experts:
        out = [{"id": s.id, "kinds": s.kinds, "enabled": s.id in enabled} for s in model.registry.specs()]
    else:
        for key in files_for([]):
            if not matches(args.weights / key, ASSETS[key], hash_file=False):
                parser.error(f"Missing or incomplete {key}. Run prepare.py first.")
        import torch
        from PIL import Image
        torch.set_num_threads(min(torch.get_num_threads(), 3))
        with Image.open(args.image) as img:
            result = model.predict(img, args.question, budget=args.budget, strategy=args.strategy)
        errors = [c for c in result["calls"] if c["status"] == "error"]
        out = result if args.trace or errors else result["answer"]
        if errors:
            print(json.dumps(out, ensure_ascii=False, indent=2))
            raise SystemExit(1)
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
