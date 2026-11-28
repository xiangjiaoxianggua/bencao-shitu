"""Spatial binding methods from the study predictor; the installed core is supplied by the runner."""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from model import BRANCHES
from typed_experts import request_domains


def valid_rect(rect, size):
    if not isinstance(rect, (list, tuple)) or len(rect) != 4 or not all(isinstance(x, (int, np.integer)) for x in rect):
        return False
    x0, y0, x1, y1 = rect
    return 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]


class ReviewContext:
    def __init__(self, core):
        self.core = core

    def _resolve_candidates(self, image, parts):
        pending = [p for p in parts if p.get("crop") is None and p.get("candidates")]
        if not pending:
            return
        occupied = {tuple(p["crop"]) for p in parts if p.get("crop") is not None}
        available = sorted({tuple(box) for p in pending for box in p["candidates"]
                            if valid_rect(box, image.size) and tuple(box) not in occupied})
        if not available or len(available) < len(pending):
            return
        # A neutral image question appeared in the router's original training. The score here
        # estimates each crop's visual domain without telling the router the expected answer.
        neutral = "请识别这张图片。"
        question_vector = self.core.question_pool(neutral)
        visual_domain = []
        for box in available:
            inputs = self.core.prepare(image.crop(box), neutral)
            visual = self.core.image_features(inputs).float().mean(0)
            logits = self.core.router(visual, question_vector)
            visual_domain.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
        bank = np.stack(visual_domain)
        scores = np.full((len(pending),len(available)), -1.e8, dtype=np.float64)
        for row, part in enumerate(pending):
            ids = [BRANCHES.index(b) for b in request_domains(part["question"]) if b in BRANCHES]
            if not ids:
                continue
            allowed = {tuple(box) for box in part["candidates"] if valid_rect(box,image.size)}
            for j, box in enumerate(available):
                if box in allowed:
                    scores[row, j] = np.logaddexp.reduce(bank[j, ids])
        rows, cols = linear_sum_assignment(-scores)
        if any(scores[i,j] < -1.e7 for i,j in zip(rows,cols)):
            return
        best = float(scores[rows,cols].sum())
        for row, col in zip(rows,cols):
            other = scores.copy()
            other[row,col] = -1.e8
            rr,cc = linear_sum_assignment(-other)
            margin = best - float(other[rr,cc].sum())
            unique = all(other[i,j] > -1.e7 for i,j in zip(rr,cc))
            pending[row]["binding_margin"] = round(margin,4) if unique else None
            if unique and margin < math.log(2.):
                continue
            pending[row].update(crop=list(available[col]), panel="visual",
                geometry_method="visual_domain_assignment" if unique else "remaining_candidate")
