"""Image-evidenced routing for explicit material-name requests in the R6 system."""
import re

import numpy as np

from composition import field_contract
from typed_experts import BRANCHES


def probabilities(vectors, coef, intercept):
    raw = np.atleast_2d(vectors) @ coef.T + intercept
    values = np.exp(raw - raw.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


class MaterialRoute:
    @staticmethod
    def applies(question):
        contract = field_contract(question)
        if contract.kind != "name" or contract.domains != ("herb163", "fruit"):
            return False
        if re.search(r"(?:不要|不用|无需|不必|勿|不想|不需要)(?:再|去|帮我)?"
                     r"(?:识别|辨认|鉴别|猜测|给出|写出|回答|输出).{0,10}(?:药名|药材|饮片|中药)"
                     r"|(?:药名|药材名|饮片名).{0,3}(?:不用|无需|不必)(?:回答|识别|写出|提供)"
                     r"|(?:是否有|有没有|有无)(?:中药材|药材|饮片)", question):
            return False
        return bool(re.search(r"药名|叫什么|是什么|是哪|哪种|哪味|何种|何名|"
                              r"识别|辨认|鉴别|辨识|辨别|认出|认一认|品种|名称|identify|name", question, re.I))

    @staticmethod
    def assess(vector, params, *, is_pharmacy_view):
        """Score a normalized image embedding using a caller-supplied, licensed reference bank."""
        probs = probabilities(vector, params["coef"], params["intercept"])[0]
        supported = float(probs[0] + probs[1])
        similarity = float((np.asarray(params["references"], dtype=np.float32) @ vector).max())
        destination = None
        if supported >= float(params["threshold"]) and similarity >= float(params["similarity"]):
            destination = "fruit" if probs[1] >= .80 and is_pharmacy_view else "herb163"
        scores = dict.fromkeys(BRANCHES, 0.)
        if destination:
            scores[destination] = supported
        return scores, dict(material_probability=supported, fruit_probability=float(probs[1]),
                            gallery_similarity=similarity, visual_destination=destination)

