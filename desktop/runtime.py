"""Run R5 on an image and its question, with a bounded, replaceable expert catalogue."""
import math
import time
import unicodedata
from fractions import Fraction

from PIL import Image, ImageOps

from registry import ExpertRegistry, KINDS, STANDARD_KINDS, request_kind, route_candidates, select_candidates
from binding import plan
from typed_experts import axis_convention, fill_field
from composition import split_intents


def checked_plugin_records(rows, spec, score):
    if not isinstance(rows, list):
        raise TypeError("observe() must return a list")
    records = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("value"), str) or not row["value"].strip():
            raise ValueError("Each observation needs a nonempty text value")
        raw = row.get("raw_score")
        if type(raw) not in (float, int) or not 0 <= raw <= 1:
            raise ValueError("raw_score must be finite and in [0,1]")
        box = row.get("box")
        if box is not None and (not isinstance(box, (list,tuple)) or len(box) != 4 or
                not all(type(n) in (int,float) and 0 <= n <= 1 for n in box) or
                box[2] < box[0] or box[3] < box[1]):
            raise ValueError("box must be normalized xyxy")
        if spec.domain in ("acupoint","detection","ocr") and box is None:
            raise ValueError("A spatial expert must provide normalized coordinates")
        above = row.get("above_threshold")
        if spec.domain == "tongue" and type(above) is not bool:
            raise ValueError("A tongue attribute needs a threshold decision")
        weight = score if spec.domain == "acupoint" else (1-raw if above is False else raw)*score
        record = dict(expert=spec.id, domain=spec.domain, value=row["value"], raw_score=float(raw),
                      route_score=score, weight=weight, box=box, calibrated_score=None,
                      above_threshold=above, score_kind="plugin_native")
        for key in ("score_kind", "execution_path"):
            if key in row:
                if not isinstance(row[key],str) or not row[key].strip():
                    raise ValueError(f"{key} must be a nonempty text string")
                record[key] = row[key]
        if "margin" in row:
            if type(row["margin"]) not in (int,float) or not math.isfinite(row["margin"]):
                raise ValueError("margin must be finite")
            record["margin"] = row["margin"]
        if "source" in row:
            import json
            json.dumps(row["source"], allow_nan=False)
            record["source"] = row["source"]
        records.append(record)
    return records


def check_request_options(strategy, budget, threshold):
    if strategy not in ("adaptive","typed_rescue","fixed1","fixed2"):
        raise ValueError("Unknown routing strategy")
    if budget is not None and (type(budget) not in (int,float) or not math.isfinite(budget) or budget < 0):
        raise ValueError("budget must be finite and nonnegative")
    if threshold is not None and (type(threshold) not in (int,float) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be in [0,1]")


class AdaptiveVisionModel:
    def __init__(self, device="cpu", *, weights, plugins=()):
        if device not in ("xpu","cuda","cpu"):
            raise ValueError("Unknown device")
        self.weights = weights
        self.device_name = device
        self.registry = ExpertRegistry(plugins)
        self._legacy = None

    @property
    def legacy(self):
        if self._legacy is None:
            from model import ExpertVisionModel
            from review_context import ReviewContext
            self._legacy = ReviewContext(ExpertVisionModel(self.device_name, self.weights))
        return self._legacy

    def _scores(self, image, question, cached_visual):
        import torch
        core = self.legacy.core
        with torch.inference_mode():
            inputs = core.prepare(image,question)
            visual = core.image_features(inputs) if cached_visual is None else cached_visual
            scores = core.router(visual.float().mean(0),core.question_pool(question)).sigmoid().tolist()
        return dict(zip(KINDS,scores,strict=True)), inputs, visual

    def _observe(self, spec, image, question, score):
        if spec.path is not None:
            rows = self.registry.handler(spec)(image, question, score=score)
            return checked_plugin_records(rows, spec, score)
        import torch
        with torch.inference_mode():
            return [{**item.record(), "domain":spec.domain}
                    for item in self.legacy.core.observe(spec.domain,image,score)]

    def _generate(self, inputs, visual, records, max_tokens):
        from model import Evidence
        import torch
        core = self.legacy.core
        # The inherited visual fusion layer consumes domain labels; the public trace keeps provider IDs.
        evidence = [Evidence(expert=r["domain"], value=r["value"], raw_score=r["raw_score"],
                             route_score=r["route_score"], box=r["box"], calibrated_score=r.get("calibrated_score"),
                             above_threshold=r.get("above_threshold")) for r in records]
        with torch.inference_mode():
            args = core.fuse(inputs, visual, evidence)
            output = core.qwen.generate(**args, do_sample=False, max_new_tokens=max_tokens,
                                        pad_token_id=core.processor.tokenizer.pad_token_id)
            offset = int(args["input_ids"].shape[1])
            sequence = output[0,offset:]
            answer = core.processor.tokenizer.decode(sequence,skip_special_tokens=True).strip()
        return answer or None, int(sequence.numel()), offset

    def _field(self, image, question, rect, canvas_size, coordinate_question, *, strategy, budget,
               threshold, max_tokens, visual_cache):
        from policy import DEFAULT_THRESHOLD
        start = time.perf_counter()
        kind, domains = request_kind(self.registry, question)
        available = self.registry.specs(enabled_only=True)
        scores, inputs, visual = {}, None, None
        reused = False
        if any(s.domain in domains and kind in s.kinds for s in available):
            key = tuple(rect)
            reused = key in visual_cache
            scores, inputs, visual = self._scores(image, question, visual_cache.get(key))
            visual_cache[key] = visual
        kind, candidates = route_candidates(self.registry, question, scores)
        selected = select_candidates(self.registry, candidates, strategy=strategy, budget=budget,
                                     threshold=threshold,kind=kind)
        if kind == "open" and max_tokens <= 0:
            selected = []
        cutoff = DEFAULT_THRESHOLD if threshold is None else threshold
        rescued = strategy=="typed_rescue" and bool(selected) and candidates[selected[0]] <= cutoff
        calls, evidence, replies = [], [], []
        input_tokens = int(inputs.input_ids.shape[1]) if inputs is not None else 0
        output_tokens = 0
        for expert_id in selected:
            spec = self.registry.spec(expert_id)
            marked = time.perf_counter()
            call = dict(expert_id=expert_id, cost=spec.cost)
            try:
                records = self._observe(spec,image,question,candidates[expert_id])
                answer = None
                if records and kind != "open":
                    if kind in STANDARD_KINDS:
                        answer = fill_field(kind,question,records,coordinate_question,rect,canvas_size,image.size)
                    else:
                        answer = max(records,key=lambda r:r["weight"])["value"]
                if answer is not None:
                    replies.append((expert_id, answer, max(r["weight"] for r in records)))
                evidence.extend(records)
                call.update(status="ok" if records else "empty", observations=len(records))
            except Exception as exc:
                call.update(status="error", error_type=type(exc).__name__, error=str(exc), observations=0)
            call["elapsed_s"] = round(time.perf_counter()-marked,6)
            calls.append(call)
        # Each provider's structured field is indivisible. In particular, duplicating a detector must
        # never double an object count. All providers' observations remain visible for disagreement analysis.
        answer, winner, conflicts = None, None, []
        if kind == "open" and evidence:
            answer, output_tokens, input_tokens = self._generate(inputs,visual,evidence,max_tokens)
        elif replies:
            winner, answer, _ = max(replies,key=lambda r:r[2])
            conflicts = [key for key, other, _ in replies if other != answer]
        if answer is not None:
            reason = None
        elif kind == "open" and max_tokens <= 0:
            reason = "generation_budget_exhausted"
        elif not candidates:
            reason = "no_compatible_expert"
        elif not selected:
            reason = "no_expert_within_policy_or_budget"
        elif calls and all(call["status"]=="error" for call in calls):
            reason = "all_experts_failed"
        else:
            reason = "no_usable_evidence"
        elapsed = round(time.perf_counter()-start,6)
        return dict(answer=answer, answer_source="abstention" if reason else (
                        "generated_from_evidence" if kind=="open" else "typed_evidence"),
                    output_type=kind, selected=selected, calls=calls, call_count=len(calls),
                    total_cost=float(spent(calls)), eligible=list(candidates),
                    routing_scores=scores, candidate_scores=candidates,
                    route_trace=dict(strategy=strategy,budget=float(budget) if budget is not None else None,
                        field_vision="reused" if reused else "computed" if scores else "unused",
                        typed_rescue=rescued,
                        score_sources={key:("frozen_domain_head" if self.registry.spec(key).domain in KINDS
                                             else "declared_keywords") for key in candidates},
                        threshold=cutoff if strategy in ("adaptive","typed_rescue") else None,
                        winner=winner,disagreeing_providers=conflicts), evidence=evidence,
                    forced=False, abstention_reason=reason, elapsed_s=elapsed, input_tokens=input_tokens,
                    output_tokens=output_tokens, coordinate_frame=axis_convention(question) or
                        axis_convention(coordinate_question) or "local")

    def predict(self, image, question, max_new_tokens=384, *, strategy="adaptive", budget=None, threshold=None):
        """The expert cost budget covers the whole question, in subquestion order. Failed attempts count."""
        if not isinstance(image, Image.Image) or not isinstance(question,str) or not question.strip():
            raise ValueError("Supply a PIL image and nonempty question")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        check_request_options(strategy,budget,threshold)
        with self.registry.lock:
            return self._predict(image,question,max_new_tokens,strategy,budget,threshold)

    def _predict(self,image,question,max_tokens,strategy,budget,threshold):
        start = time.perf_counter()
        image = ImageOps.exif_transpose(image).convert("RGB")
        parts = plan(image,question)
        if not parts:
            same_view = split_intents(question)
            if same_view:
                parts = [dict(key=key,question=clause,crop=[0,0,*image.size],panel="full",
                              geometry_method="same_view_intents",candidates=[])
                         for key,clause in zip("ABCD",same_view)]
        visual_cache = {}
        if not parts:
            answer = self._field(image,question,[0,0,*image.size],image.size,"",strategy=strategy,
                                 budget=budget,threshold=threshold,max_tokens=max_tokens,visual_cache=visual_cache)
            return {**answer,"answer_mode":"single","image_size":list(image.size),
                    "elapsed_s":round(time.perf_counter()-start,6)}
        # Custom capabilities lack a trained visual head for semantic region assignment.
        # Preserve explicit coordinates and abstain on unresolved extension regions.
        known = [p for p in parts if request_kind(self.registry,p["question"])[1] or p.get("crop") is not None]
        if any(p.get("crop") is None and p.get("candidates") for p in known):
            import torch
            with torch.inference_mode():
                self.legacy._resolve_candidates(image,known)
        shared = unicodedata.normalize("NFKC",question).replace("\r\n","\n")
        for step in parts:
            shared = shared.replace(step["question"],"",1)
        fields, calls, selected, observations = {}, [], [], []
        used_tokens, input_tokens = 0, 0
        for step in parts:
            key, rect = step["key"], step["crop"]
            if key in fields:
                raise ValueError(f"Duplicate output key: {key}")
            if rect is None:
                result = dict(answer=None,answer_source="unresolved_region",abstention_reason="unresolved_region",
                              calls=[],selected=[],eligible=[],evidence=[],routing_scores={},candidate_scores={},
                              call_count=0,total_cost=0,output_tokens=0,input_tokens=0)
            else:
                remaining = None if budget is None else Fraction(str(budget))-spent(calls)
                result = self._field(image.crop(rect),step["question"],rect,image.size,shared,strategy=strategy,
                                     budget=remaining,threshold=threshold,max_tokens=max_tokens-used_tokens,
                                     visual_cache=visual_cache)
            fields[key] = {**step,**result}
            calls.extend({**c,"field":key} for c in result["calls"])
            selected.extend(e for e in result["selected"] if e not in selected)
            observations.extend({**r,"field":key,"source_rect":rect} for r in result["evidence"])
            used_tokens += result["output_tokens"]
            input_tokens += result["input_tokens"]
        return dict(answer={key:field["answer"] for key,field in fields.items()},answer_source="bound_fields",
                    answer_mode="multi",selected=selected,evidence=observations,parts=fields,calls=calls,
                    call_count=len(calls),total_cost=float(spent(calls)),
                    input_tokens=input_tokens,output_tokens=used_tokens,forced=False,mode="internal",
                    image_size=list(image.size),elapsed_s=round(time.perf_counter()-start,6))


def spent(calls):
    return sum((Fraction(str(call["cost"])) for call in calls), start=Fraction(0))
