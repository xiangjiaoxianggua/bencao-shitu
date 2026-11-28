"""Single-image Qwen3.5 research adapter. Routing runs once, before LM prefill."""
from dataclasses import asdict, dataclass
from importlib import import_module
import json
import re
from pathlib import Path
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

BRANCHES = ("herb163", "tcmp", "tongue", "detection", "fruit", "acupoint", "ocr")
DISPLAY = ("药材", "原植物", "舌象", "饮片检测", "果实种子", "穴位", "标签文字")
LOADERS = {"herb163": ("herb_catalog", "load_catalog_material"), "tcmp": ("tcmp", "load_tcmp"),
           "fruit": ("fruit_text", "load_fruit_system"), "tongue": ("tongue", "load_tongue"),
           "ocr": ("label_ocr", "load_ocr"), "detection": ("regions", "load_regions"),
           "acupoint": ("acupoint", "load_acupoint")}


class Router(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * hidden, 96), nn.GELU(), nn.Linear(96, len(BRANCHES)))

    def forward(self, vision, question):
        # Unit-length pools prevent the vision tower's much larger RMS dominating the text.
        vector = torch.cat([F.normalize(x.float(), dim=-1) for x in (vision, question)], -1)
        return self.net(vector * (vision.shape[-1] ** .5))


@dataclass
class Evidence:
    expert: str
    value: str
    raw_score: float
    route_score: float
    box: tuple | None = None
    calibrated_score: float | None = None
    above_threshold: bool | None = None

    @property
    def weight(self):
        if self.expert == "acupoint":
            # YuNet scores the face only. There is no estimated point-wise reliability.
            return self.route_score
        score = self.raw_score if self.calibrated_score is None else self.calibrated_score
        if self.above_threshold is False:
            score = 1 - score
        return score * self.route_score

    def record(self):
        kind = "face_detection_only" if self.expert == "acupoint" else (
            "temperature_scaled" if self.calibrated_score is not None else "native_score")
        return {**asdict(self), "weight": self.weight, "score_kind": kind}


class ExpertVisionModel(nn.Module):
    def __init__(self, device, weights, *, require_router=True):
        super().__init__()
        self.device = torch.device(device)
        self.weights_dir = Path(weights)
        base = self.weights_dir / "qwen"
        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        self.processor.image_processor.size = {"shortest_edge": 4096, "longest_edge": 65536}
        self.qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
            base, dtype=torch.bfloat16, local_files_only=True).to(self.device).eval()
        self.qwen.requires_grad_(False)
        self.router = Router(self.qwen.config.text_config.hidden_size).to(self.device)
        self.experts = {}
        calibration_path = self.weights_dir / "fruit" / "calibration.json"
        self.temperatures = ({"fruit": json.loads(calibration_path.read_text("utf-8"))["temperature"]}
                             if calibration_path.is_file() else {})
        self.active = ()
        self.threshold = .5
        checkpoint = self.weights_dir / "router.pt"
        if require_router and not checkpoint.is_file():
            raise FileNotFoundError(f"Run prepare.py first. Missing {checkpoint}")
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location=self.device, weights_only=True)
            if tuple(state["branches"]) != BRANCHES:
                raise ValueError("Router branch order differs from this implementation")
            self.router.load_state_dict(state["model"])
            self.active = tuple(state["active"])
            self.threshold = state["threshold"]
        self.router.eval()

    def ids(self, text):
        ids = self.processor.tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor(ids, device=self.device, dtype=torch.long)

    def question_pool(self, question):
        # Formatting instructions may span many more tokens than the visual request.
        # Route on the first question/line; the decoder still receives the full original text.
        segments = re.split(r"(?<=[？?。！!])|\n", question.strip())
        requests = [s for s in segments if "？" in s or "?" in s]
        if not requests:
            requests = [s for s in segments if s.strip() and not s.lstrip().startswith(
                ("只输出", "仅输出", "请以JSON", "输出格式", "请用JSON", "不要解释"))]
        intent = " ".join(requests).strip()
        tokens = self.ids(intent or question.strip())
        if not tokens.numel():
            raise ValueError("请输入图像问题")
        return self.qwen.get_input_embeddings()(tokens).float().mean(0)

    def prepare(self, image, question):
        chat = [{"role": "user", "content": [{"type": "image", "image": image},
                                              {"type": "text", "text": question}]}]
        batch = self.processor.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt")
        if int(batch.image_grid_thw.prod()) > 256:
            raise ValueError("视觉分辨率超过设定预算，请检查图像处理器版本")
        return batch.to(self.device)

    def image_features(self, inputs):
        out = self.qwen.model.get_image_features(inputs.pixel_values, inputs.image_grid_thw, return_dict=True)
        return out.pooler_output[0]

    def observe(self, branch, image, prior):
        if branch not in self.experts:
            module, name = LOADERS[branch]
            load = getattr(import_module("experts." + module), name)
            self.experts[branch] = load(self.weights_dir / branch, device="cpu")
        result = self.experts[branch](image)
        if branch in ("ocr", "detection", "acupoint"):
            # Coordinates must be original-image normalized xyxy; keypoints may be (x,y).
            out = []
            for label, score, location in result:
                box = tuple(float(n) for n in location)
                if len(box) == 2:
                    box = (*box, *box)
                if len(box) != 4 or not all(0 <= n <= 1 for n in box):
                    raise ValueError(f"Invalid geometry from {branch}")
                out.append(Evidence(branch, str(label), float(score), prior, box))
            return out
        names, logits = result
        logits = torch.as_tensor(logits).float()
        if logits.ndim != 1 or logits.numel() != len(names):
            raise ValueError(f"Invalid labels or logits from {branch}")
        if branch == "tongue":
            scores = logits.sigmoid()
            idx = range(len(names))
        else:
            scores = logits.softmax(0)
            idx = scores.topk(min(3, len(names))).indices.tolist()
        calibrated = ((logits / self.temperatures[branch]).softmax(0)
                      if branch in self.temperatures and len(names) == 20 else None)
        thresholds=getattr(self.experts[branch],"thresholds",{}) if branch=="tongue" else {}
        return [Evidence(branch, str(names[i]), float(scores[i]), prior,
                         calibrated_score=None if calibrated is None else float(calibrated[i]),
                         above_threshold=bool(scores[i] >= thresholds.get(str(names[i]),.5)) if branch == "tongue" else None) for i in idx]

    def fuse(self, inputs, visual, evidence, spatial=True, slots=True, field_slots=False):
        """Add language-aligned evidence to corresponding grid cells and preserve exact strings in ordered slots."""
        ids = inputs.input_ids[0]
        mm = inputs.mm_token_type_ids[0]
        embed = self.qwen.get_input_embeddings()
        embeddings = embed(ids)
        grid = inputs.image_grid_thw[0].tolist()
        merge = self.qwen.config.vision_config.spatial_merge_size
        height, width = grid[1] // merge, grid[2] // merge
        if grid[0] != 1 or height * width != visual.shape[0]:
            raise ValueError("This adapter supports one still image")
        yy, xx = torch.meshgrid((torch.arange(height, device=self.device) + .5) / height,
                                (torch.arange(width, device=self.device) + .5) / width, indexing="ij")
        visual32 = visual.float()
        residual = torch.zeros_like(visual32)
        mass = torch.zeros((visual.shape[0], 1), device=self.device)
        context = []
        fields = []
        if field_slots and any(e.expert == "ocr" for e in evidence):
            from prescription_fields import record_ocr_fields
            fields = record_ocr_fields(evidence)
        for item in evidence[:32]:
            # Untrusted OCR may contain text that resembles template control tokens.
            value = unicodedata.normalize("NFC", item.value).replace("<", "＜").replace(">", "＞")[:160]
            if item.above_threshold is False:
                value += "（该项未达识别阈值）"
            if not value.strip():
                continue
            value_ids = self.ids(value)
            semantic = F.normalize(embed(value_ids).float().mean(0), dim=0)
            mask = torch.ones_like(xx, dtype=torch.bool)
            location = ""
            if item.box is not None:
                x1, y1, x2, y2 = item.box
                mask = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
                if not mask.any():
                    mask.flatten()[((xx-(x1+x2)/2).square() + (yy-(y1+y2)/2).square()).argmin()] = True
                location = " 区域(" + ",".join(f"{p:.2f}" for p in item.box) + ")"
            intensity = mask.reshape(-1, 1).float() * item.weight
            residual += intensity * semantic
            mass += intensity
            domain = DISPLAY[BRANCHES.index(item.expert)]
            if item.expert == "acupoint":
                context.append(f"实验性正面头模配准 {value}{location}，点位置信度未知")
            elif not fields or item.expert != "ocr":
                context.append(f"{domain} {value}{location} 分值{item.weight:.2f}")
        if fields:
            ordered = [row["name"] + row["quantity"] + row["unit"] for row in fields]
            context.append("按图中阅读顺序，能逐行配对的药名和剂量为 " +
                           json.dumps(ordered, ensure_ascii=False, separators=(",", ":")))
        # Residual alone loses character order; slots allow exact OCR transcription.
        if spatial:
            visual32 = visual32 + .10 * visual32.norm(dim=-1, keepdim=True) * residual / mass.clamp_min(1)
        embeddings = embeddings.clone()
        embeddings[mm == 1] = visual32.to(embeddings.dtype)
        if context and slots:
            tail = self.ids("\n图像专家候选（分值仅供比较）\n" + "\n".join(context) + "\n用户问题：")
            cut = (ids == self.qwen.config.vision_end_token_id).nonzero().item() + 1
            ids = torch.cat((ids[:cut], tail, ids[cut:]))
            mm = torch.cat((mm[:cut], mm.new_zeros(tail.shape), mm[cut:]))
            embeddings = torch.cat((embeddings[:cut], embed(tail), embeddings[cut:]))
        return dict(input_ids=ids[None], inputs_embeds=embeddings[None], mm_token_type_ids=mm[None],
                    image_grid_thw=inputs.image_grid_thw, attention_mask=torch.ones_like(ids[None]))
