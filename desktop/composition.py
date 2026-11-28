"""Resolve explicit, same-view requests for distinct output types."""
import re
import unicodedata


from binding import OUTPUT, PART_MARK, SIDE_PHOTO
from typed_experts import BRANCHES, classify_request


PANEL = re.compile(r"拼图|合图|面板|子图|分图|多图|左右图|上下图|两(?:张|幅|图)|第[一二三四1234](?:张|幅)")
BOUNDARY = re.compile(r"\s*(?:[，,；;。！？?!\n]+\s*(?:并且|同时|另外|其次|然后|以及|还要|并)?|并且|同时|另外|其次|然后|以及|还要|并|和|与)\s*")
FORMAT = re.compile(r"(?:请|仅|只)?(?:返回|输出|填写|回答)\s*(?:以下)?(?:JSON|格式)|(?:字段|键名)为", re.I)


def field_contract(question):
    parsed = classify_request(question)
    # An interrogative such as "品种为何" asks for identity. A causal "为何"
    # remains open unless the clause ends in this nominal construction.
    if parsed.kind == "open" and re.search(r"(?:种名|品种|名称|药名)为何[?？。！!\s]*$", question):
        query = re.sub(r"为何[?？。！!\s]*$", "叫什么", question)
        return classify_request(query)
    return parsed


def split_intents(question):
    """Conservative fallback for R4.plan. Return clauses only for disjoint domains.

    Instructions involving multiple pictures must use the region planner. A clause
    with unknown or overlapping task semantics makes the whole fallback decline.
    """
    text = unicodedata.normalize("NFKC", question).strip()
    if SIDE_PHOTO.search(text) or PANEL.search(text) or PART_MARK.search(text):
        return ()
    stops = [match.start() for pattern in (OUTPUT, FORMAT) if (match := pattern.search(text))]
    if stops:
        text = text[:min(stops)]
    clauses = tuple(c.strip(" \t\n.,;!?。，；！？") for c in BOUNDARY.split(text) if c.strip(" \t\n.,;!?。，；！？"))
    if not 2 <= len(clauses) <= 4:
        return ()
    covered = set()
    for clause in clauses:
        parsed = field_contract(clause)
        if parsed.kind == "open":
            return ()
        if covered.intersection(parsed.domains):
            return ()
        covered.update(parsed.domains)
    return clauses


def intent_scores(core, vision, questions):
    """Reuse a pooled visual vector; obtain separate scores and their domain-wise maximum."""
    vectors = [core.router(vision, core.question_pool(q)).sigmoid().tolist() for q in questions]
    scores = [dict(zip(BRANCHES, v, strict=True)) for v in vectors]
    union = {name: max(row[name] for row in scores) for name in BRANCHES}
    return scores, union


def pooled_scores(core, vision, question):
    clauses = split_intents(question)
    return intent_scores(core, vision, clauses or (question,))[1]
