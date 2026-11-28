"""Fit the seven-domain pre-decoder router on a supplied train/validation split."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from model import BRANCHES, ExpertVisionModel
from prepare import HERE

PROMPTS = {
    "herb163": ["这是什么中药材？", "照片里这味饮片叫什么名字？", "请根据图像辨认这味药材，只给药名。",
                "请识别图中展示的中药饮片，并写出名称。", "能看出来标本盘里放的是哪种药材吗？"],
    "tcmp": ["请辨认药用原植物。", "这株植物叫什么？", "照片中的活体植物属于哪个物种？",
             "请鉴别这株草药的原植物种名。", "这种植物的中文名是什么？"],
    "tongue": ["这张裁好的舌体图中能看到哪些特征？", "舌面有裂纹、红点或齿痕吗？", "描述舌象。",
               "请判断这个舌体有哪些能看清的可见属性。", "图中的舌面呈现什么形态特征？"],
    "detection": ["框出图中每个饮片目标。", "给出各个药材的位置与名称。", "这些药材分别在哪里？给出检测框。",
                  "请检测这张照片里的药材并列出各自的位置。", "找出托盘中所有饮片，逐一画框。"],
    "fruit": ["这是什么中药果实或种子？", "辨认图中的果实类药材。", "请给出这份种子标本的药名。",
              "请判断图中药用果实的品种。", "这种果实种子类中药叫什么名字？"],
    "acupoint": ["请定位图中的穴位。", "给出面部穴位的坐标。", "标出可见的穴位点。",
                 "请问画面中穴位在哪个位置？", "列出这个人脸上可定位的腧穴。"],
    "ocr": ["请读出标签上的药名和剂量。", "把图片上的文字逐行抄下来。", "这张处方写了什么？请保留原单位。",
            "请照原样识别药袋标签的内容，抄录药名和克数。", "处方上的每一行是什么药，分别多少克？"],
}
NEUTRAL = ["请识别这张图片。", "图中是什么？"]
NEGATIVE = ["今天天气如何？", "请写一首诗。", "请估计这个商品的价格。"]
COMBINED = {"herb163": "请识别药材名称，并给出每个饮片的框。",
            "fruit": "请辨认这种药用果实，同时检测它在图中的位置。"}
def images(manifest):
    for line in manifest.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        domain, split = row["domain"], row["split"]
        if domain not in BRANCHES or split not in {"train", "val"}:
            raise ValueError(f"Invalid domain or split in {row}")
        yield domain, manifest.parent / row["image"], split


def train(device, weights, source, destination):
    torch.manual_seed(1107)
    torch.set_num_threads(4)
    core = ExpertVisionModel(device, weights, require_router=False)
    # Reinitialise even if an earlier checkpoint is installed.
    torch.manual_seed(1107)
    for layer in core.router.net:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    rows = []
    templates = {p for ps in PROMPTS.values() for p in ps} | set(NEUTRAL + NEGATIVE + list(COMBINED.values()))
    zero = torch.zeros(core.qwen.config.text_config.hidden_size, device=core.device)
    train_images = []
    manifest = []
    with torch.no_grad():
        qp = {p: core.question_pool(p) for p in templates}
        def add(split, v, p, labels):
            target = torch.tensor([b in labels for b in BRANCHES], device=core.device, dtype=torch.float)
            rows.append((split, v, qp[p], target))
        for ix, (domain, path, split) in enumerate(images(source)):
            with Image.open(path) as img:
                inputs = core.prepare(img.convert("RGB"), NEUTRAL[0])
            v = core.image_features(inputs).float().mean(0)
            manifest.append({"domain": domain, "file": str(path.relative_to(source.parent)) if path.is_relative_to(source.parent) else path.name, "split": split})
            if split == "train":
                train_images.append(v)
            add(split, v, NEUTRAL[ix % 2], [domain])
            add(split, v, PROMPTS[domain][ix % len(PROMPTS[domain])], [domain])
            if domain in ("herb163", "fruit"):
                add(split, v, PROMPTS["detection"][ix % len(PROMPTS["detection"])], ["detection"])
                # On an unspecified material-naming question the broad specialist is relevant.
                add(split, v, PROMPTS["herb163"][(ix+1) % len(PROMPTS["herb163"])], ["herb163"])
                add(split, v, COMBINED[domain], [domain, "detection"])
            add(split, v, NEGATIVE[ix % 3], [])
        # Explicit specialty requests may have no labelled ROI corpus yet.
        # Vision dropout lets these rows teach intent, not a spurious image background.
        for _ in range(15):
            for branch, ps in PROMPTS.items():
                for text in ps:
                    add("train", zero, text, [branch])
            for text in NEGATIVE + NEUTRAL:
                add("train", zero, text, [])
    if not train_images or not any(row[0] == "val" for row in rows):
        raise ValueError("Supply train and val image rows in the input manifest")
    vt, qt, yt = [torch.stack([r[i] for r in rows if r[0] == "train"]) for i in (1, 2, 3)]
    vv, qv, yv = [torch.stack([r[i] for r in rows if r[0] == "val"]) for i in (1, 2, 3)]
    opt = torch.optim.AdamW(core.router.parameters(), lr=.0015, weight_decay=.02)
    core.router.train()
    for _ in range(36):
        for idx in torch.randperm(len(vt)).split(64):
            v = vt[idx]
            v = v * (torch.rand((len(v), 1), device=core.device) > .12)
            logits = core.router(v, qt[idx])
            loss = F.binary_cross_entropy_with_logits(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    core.router.eval()
    with torch.no_grad():
        pred = core.router(vv, qv).sigmoid() >= .5
    # Limit automatic use to domains with usable weights. Acupoint requires explicit invocation.
    active = [b for b in BRANCHES if b != "acupoint"]
    checkpoint = {"model": {k: v.cpu() for k,v in core.router.state_dict().items()},
                  "branches": list(BRANCHES), "active": active, "threshold": .5}
    dest = destination
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, dest / "router.pt")
    summary = {"train_queries": len(vt), "validation_queries": len(vv),
               "validation_exact_sets": int((pred == yv.bool()).all(1).sum()),
               "images": dict(Counter(r["domain"] + "/" + r["split"] for r in manifest)),
               "params": sum(p.numel() for p in core.router.parameters()), "manifest": manifest}
    (dest / "router_fit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k,v in summary.items() if k != "manifest"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("manifest", type=Path, help="JSONL, one domain/image/split row per image")
    ap.add_argument("--weights", type=Path, default=HERE / "work" / "weights")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "fitted")
    args = ap.parse_args()
    train(args.device, args.weights, args.manifest, args.out)
