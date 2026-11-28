"""Convert the IIC Apache-2.0 Chinese-CLIP checkpoint to the mobile-size FP16 visual tower."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch
from safetensors.torch import save_file
from transformers import ChineseCLIPVisionConfig, ChineseCLIPVisionModel

REVISION = "e6d9ca1cf467fb979d8511ed8349d29bdfd8ea1b"
URL = "https://www.modelscope.cn/models/iic/multi-modal_clip-vit-base-patch16_zh/resolve/" + REVISION + "/pytorch_model.bin"
SOURCE_SHA256 = "7198e28a6741c77c78df6ada4f4071aedb3ee3c57425f5fff0cf8603bc04a14d"


EXPECTED_SHA256 = "c2cf47d307018d0b95e4726b76ef6823f1f261f3ff3e640bfdc75b5500ce9841"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


visual_names = {
    "embeddings.class_embedding":"class_embedding",
    "embeddings.patch_embedding.weight":"conv1.weight",
    "embeddings.position_embedding.weight":"positional_embedding",
}
layer_names = {"self_attn.out_proj":"attn.out_proj","layer_norm1":"ln_1",
               "mlp.fc1":"mlp.c_fc","mlp.fc2":"mlp.c_proj","layer_norm2":"ln_2"}


def tensor(source, key):
    split, transpose = None, False
    if key.startswith("text_model."):
        name = "bert." + key.removeprefix("text_model.")
    elif key in ("text_projection.weight", "visual_projection.weight"):
        name = "text_projection" if key.startswith("text") else "visual.proj"
        transpose = True
    elif key == "logit_scale":
        name = key
    else:
        suffix = key.removeprefix("vision_model.")
        if suffix.startswith("encoder.layers."):
            layer, op, param = re.fullmatch(r"encoder\.layers\.(\d+)\.(.+)\.(weight|bias)", suffix).groups()
            if op in ("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj"):
                split = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj"].index(op)
                field = "attn.in_proj_" + param
            else:
                field = layer_names[op] + "." + param
            name = "visual.transformer.resblocks." + layer + "." + field
        else:
            name = "visual." + visual_names.get(suffix,suffix.replace("pre_layrnorm","ln_pre").replace("post_layernorm","ln_post"))
    expected = source[name]
    if split is not None:
        expected = expected.chunk(3,0)[split]
    if transpose:
        expected = expected.T
    return expected


def convert(weights, target):
    if sha256(weights) != SOURCE_SHA256:
        raise ValueError("Chinese-CLIP upstream checkpoint SHA-256 mismatch")
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    source = {name.removeprefix("module."): value for name, value in state.items()}
    with torch.device("meta"):
        net = ChineseCLIPVisionModel(ChineseCLIPVisionConfig(patch_size=16))
    data = {key: tensor(source, "vision_model."+key).half().contiguous()
            for key in net.state_dict()}
    data["projection"] = tensor(source, "visual_projection.weight").half().contiguous()
    save_file(data, str(target))


def prepare(target, *, checkpoint=None, offline=False):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as location:
        temp = Path(location)
        if checkpoint is None:
            if offline:
                raise FileNotFoundError("Supply the verified IIC checkpoint or the released FP16 tower for offline installation")
            checkpoint = temp / "pytorch_model.bin"
            with urlopen(URL, timeout=120) as source, checkpoint.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024*1024)
        result = temp / "vision.safetensors"
        convert(Path(checkpoint), result)
        if sha256(result) != EXPECTED_SHA256:
            raise ValueError("Exported visual tower differs from the release manifest")
        result.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Local official IIC checkpoint")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.target, checkpoint=args.checkpoint, offline=args.offline)
