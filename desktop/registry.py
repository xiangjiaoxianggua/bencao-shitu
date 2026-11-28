"""Manifest discovery and expert selection, independent of the model and device."""
from dataclasses import dataclass
from fractions import Fraction
from importlib import util
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from threading import RLock
from types import ModuleType
import unicodedata

from composition import field_contract

KINDS = {
    "herb163": ("name", "open"), "tcmp": ("name", "open"),
    "tongue": ("attributes", "open"), "detection": ("boxes", "count", "open"),
    "fruit": ("name", "open"), "acupoint": ("points", "open"),
    "ocr": ("transcription", "open"),
}
STANDARD_KINDS = frozenset(k for kinds in KINDS.values() for k in kinds)


@dataclass(frozen=True)
class ExpertSpec:
    id: str
    domain: str
    kinds: tuple
    cost: float
    keywords: tuple = ()
    path: Path | None = None
    function: str | None = None


def normalized(text):
    return unicodedata.normalize("NFKC", text).casefold()


def requested_word(text, word):
    word = normalized(word)
    for match in re.finditer(re.escape(word), text):
        before = text[max(0, match.start()-36):match.start()]
        after = text[match.end():match.end()+18]
        if re.search(r"(?:忽略|跳过|排除|无视|无需|不用|不必|不要|请勿|别|不)(?:再|额外|去)?"
                     r"(?:解码|扫读|扫描|识别|读取|读|处理|解析|抄录|转录|考虑|关注|管|看)?"
                     r"(?:这张|此|该|所有|任何|图中|图上的|标签上的|图片中的|画面中的|上面的|里的|的|\s)*$", before):
            continue
        if re.search(r"\b(?:ignore|skip|exclude|omit|without|do not (?:read|decode|scan))\s+(?:the\s+)?$", before):
            continue
        if re.match(r"(?:部分|内容|信息)?(?:请|也请|可)?(?:忽略|跳过|不用读|不要读|无需读取)", after):
            continue
        return True
    return False


def read_spec(directory):
    directory = Path(directory).resolve()
    item = json.loads((directory / "expert.json").read_text("utf-8-sig"))
    expert_id, domain = item["id"], item["domain"]
    if not all(isinstance(x, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]*", x)
               for x in (expert_id, domain)):
        raise ValueError("Invalid expert id or domain")
    kinds, words = item["kinds"], item.get("keywords", [])
    if not isinstance(kinds, list) or not kinds or not all(isinstance(k, str) and k.strip() for k in kinds):
        raise ValueError("kinds must be a nonempty array of output types")
    if not isinstance(words, list) or not all(isinstance(w, str) and w.strip() for w in words):
        raise ValueError("keywords must be an array of nonempty strings")
    if domain not in KINDS and (not words or len(kinds) != 1 or kinds[0] in STANDARD_KINDS):
        raise ValueError("An extension domain declares keywords and one new, scalar output type")
    if domain in KINDS and (words or not set(kinds) <= set(KINDS[domain])):
        raise ValueError("An existing domain must inherit its route score and output types")
    cost = item["cost"]
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0:
        raise ValueError("cost must be positive and finite")
    filename, _, function = item["entry"].partition(":")
    path = (directory / filename).resolve()
    if not path.is_relative_to(directory) or path.suffix != ".py" or not path.is_file() or not function.isidentifier():
        raise ValueError("entry must refer to a local Python file:function in the plugin directory")
    return ExpertSpec(expert_id, domain, tuple(kinds), float(cost), tuple(words), path, function)


class ExpertRegistry:
    """Disable preserves the capability declaration. Unregister removes it and its cached handler."""
    def __init__(self, plugins=()):
        self.lock = RLock()
        self._specs = {domain: ExpertSpec(domain, domain, kinds, 1.) for domain, kinds in KINDS.items()}
        self._disabled = set()
        self._handlers = {}
        self._packages = {}
        for directory in plugins:
            self.register(directory)

    def register(self, directory):
        spec = read_spec(directory)
        with self.lock:
            if spec.id in self._specs:
                raise ValueError(f"Expert ID already registered: {spec.id}")
            # Exact keyword overlap is safe only if the two providers agree on the output type.
            for existing in self._specs.values():
                if existing.kinds != spec.kinds and {normalized(w) for w in existing.keywords} & {normalized(w) for w in spec.keywords}:
                    raise ValueError(f"Keyword belongs to another output type: {existing.id}")
            self._specs[spec.id] = spec
        return spec.id

    def disable(self, expert_id):
        with self.lock:
            self.spec(expert_id)
            self._disabled.add(expert_id)

    def enable(self, expert_id):
        with self.lock:
            self.spec(expert_id)
            self._disabled.discard(expert_id)

    def unregister(self, expert_id):
        with self.lock:
            del self._specs[expert_id]
            self._disabled.discard(expert_id)
            self._handlers.pop(expert_id, None)
            self._forget_modules(expert_id)

    def _forget_modules(self, expert_id):
        package = self._packages.pop(expert_id, None)
        if package:
            for key in tuple(sys.modules):
                if key == package or key.startswith(package + "."):
                    sys.modules.pop(key,None)

    def spec(self, expert_id):
        return self._specs[expert_id]

    def specs(self, *, enabled_only=False):
        with self.lock:
            return tuple(s for s in self._specs.values() if not enabled_only or s.id not in self._disabled)

    def handler(self, spec):
        with self.lock:
            if self._specs.get(spec.id) != spec or spec.id in self._disabled:
                raise ValueError(f"Unavailable expert: {spec.id}")
            if spec.id not in self._handlers:
                key = hashlib.sha256(str(spec.path).encode()).hexdigest()
                package = f"_r5_expert_{key}_{id(self):x}"
                namespace = ModuleType(package)
                namespace.__path__ = [str(spec.path.parent)]
                sys.modules[package] = namespace
                self._packages[spec.id] = package
                try:
                    module_spec = util.spec_from_file_location(package+".entry",spec.path)
                    module = util.module_from_spec(module_spec)
                    sys.modules[module_spec.name] = module
                    module_spec.loader.exec_module(module)
                    callback = getattr(module,spec.function)
                    if not callable(callback):
                        raise TypeError(f"Expert entry is not callable: {spec.id}")
                except BaseException:
                    self._forget_modules(spec.id)
                    raise
                self._handlers[spec.id] = callback
            return self._handlers[spec.id]


def request_kind(registry, question):
    text = normalized(question)
    matches = {spec.kinds[0] for spec in registry.specs()
               if any(requested_word(text, word) for word in spec.keywords)}
    if len(matches) > 1:
        return "ambiguous_extension", ()
    if matches:
        return next(iter(matches)), ()
    contract = field_contract(question)
    return contract.kind, contract.domains


def route_candidates(registry, question, routing_scores):
    """Return compatible expert IDs and their scores; disabled experts keep their semantic channel."""
    kind, domains = request_kind(registry, question)
    custom_domains = {s.domain for s in registry.specs() if kind in s.kinds and
                      any(requested_word(normalized(question),word) for word in s.keywords)}
    scores = {}
    for spec in registry.specs(enabled_only=True):
        if kind not in spec.kinds:
            continue
        if spec.domain in domains:
            scores[spec.id] = routing_scores[spec.domain]
        elif spec.domain in custom_domains:
            scores[spec.id] = 1.
    return kind, scores


def select_candidates(registry, candidates, *, strategy="adaptive", budget=None, threshold=None, kind=None):
    from policy import select_experts
    costs = {key: registry.spec(key).cost for key in candidates}
    if strategy in ("adaptive","typed_rescue"):
        if strategy == "typed_rescue" and kind is None:
            raise ValueError("typed_rescue needs the actual output kind")
        selected = select_experts(candidates, costs, budget=budget, threshold=threshold)
        if selected or strategy == "adaptive" or kind not in STANDARD_KINDS or kind == "open":
            return selected
        strategy = "fixed1"
    if strategy not in ("fixed1", "fixed2"):
        raise ValueError("Unsupported routing strategy")
    remaining = None if budget is None else Fraction(str(budget))
    result = []
    for key in sorted(candidates, key=lambda name: (-candidates[name], costs[name], name)):
        cost = Fraction(str(costs[key]))
        if remaining is None or cost <= remaining:
            result.append(key)
            if remaining is not None:
                remaining -= cost
        if len(result) == int(strategy[-1]):
            break
    return result
