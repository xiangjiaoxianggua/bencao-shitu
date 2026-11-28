"""Regenerate the 118 text prototypes from the licensed IIC checkpoint and its vocabulary."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import BertTokenizer, ChineseCLIPConfig, ChineseCLIPModel
from prepare_fruit_vision import SOURCE_SHA256, sha256, tensor

VOCAB_SHA256 = "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"


@torch.inference_mode()
def build(checkpoint, vocab_dir, names_file, output):
    if sha256(checkpoint) != SOURCE_SHA256 or sha256(vocab_dir / "vocab.txt") != VOCAB_SHA256:
        raise ValueError("Unexpected checkpoint or Chinese-CLIP vocabulary")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)["state_dict"]
    source = {key.removeprefix("module."):value for key,value in state.items()}
    config = ChineseCLIPConfig(vision_config={"patch_size":16}, text_config={"vocab_size":21128, "type_vocab_size":2})
    # Instantiate normally, since transformer position indices are non-persistent buffers.
    net = ChineseCLIPModel(config).eval()
    net.load_state_dict({key:tensor(source,key) for key in net.state_dict()}, strict=True)
    tokens = BertTokenizer.from_pretrained(str(vocab_dir), local_files_only=True)
    names = json.loads(names_file.read_text("utf8"))
    prompts = ["{}", "中药材{}", "这是一张中药饮片{}的照片"]
    batches = []
    for prompt in prompts:
        rows = []
        for i in range(0, len(names), 32):
            batch = tokens([prompt.format(n) for n in names[i:i+32]], padding=True, return_tensors="pt")
            rows.append(F.normalize(net.get_text_features(**batch).pooler_output, dim=-1))
        batches.append(torch.cat(rows))
    text = F.normalize(torch.stack(batches).mean(0), dim=-1).half().numpy()
    np.savez(output, text=text, logit_scale=np.float32(net.logit_scale.exp().item()))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("vocab_dir",type=Path)
    p.add_argument("names_file",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    build(args.checkpoint,args.vocab_dir,args.names_file,args.output)
