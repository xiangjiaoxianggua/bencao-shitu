"""Conservative transcription of printed, single-ingredient medication lines."""

import math
import re
import unicodedata


NAME = r"[\u3400-\u9fff]{1,16}"
NUMBER = r"[0-9]+(?:\.[0-9]+)?"
UNIT = r"(?:毫克|微克|千克|公斤|克|毫升|升|kg|mg|μg|ug|g|ml|l)"
SEPARATOR = r"\s*(?:[:：]\s*)?"
NAME_THEN_DOSE = re.compile(fr"(?P<name>{NAME}){SEPARATOR}(?P<quantity>{NUMBER})\s*(?P<unit>{UNIT})", re.I)
DOSE_THEN_NAME = re.compile(fr"(?P<quantity>{NUMBER})\s*(?P<unit>{UNIT}){SEPARATOR}(?P<name>{NAME})", re.I)
NON_NAMES = re.compile(r"总[计重量]|合计|净重|淨重|剂量|劑量|规格|規格|每日|每[剂劑包袋次]|用法|用量|日期|研究样张|样本|樣本|处方|處方|编号|編號|药名|藥名|重量|总量")


def _same_line(a, b):
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    ha, hb = a[3] - a[1], b[3] - b[1]
    center_delta = abs(a[1] + a[3] - b[1] - b[3]) / 2
    return overlap >= .55 * min(ha, hb) and center_delta <= .55 * max(ha, hb)


def _parse_cells(cells):
    # Separate name cells may indicate competing ingredients; never concatenate them.
    if len(cells) > 1:
        names = [c for c in cells if re.fullmatch(NAME, c) and not re.fullmatch(UNIT, c, re.I)]
        if len(names) > 1 or len(cells) > 4:
            return None
    line = " ".join(cells)
    match = NAME_THEN_DOSE.fullmatch(line) or DOSE_THEN_NAME.fullmatch(line)
    if match and not NON_NAMES.search(match["name"]):
        return {key: match[key] for key in ("name", "quantity", "unit")}
    return None


def extract_pairs(rows):
    """Read OCR (text, score, xyxy) in normalized coordinates, in page order.

    Preserve recognized names/units, normalize Unicode width, skip ambiguous rows.
    Scores have no calibrated threshold here. No lexicon or patient data is consulted.
    """
    parts = []
    for value, _, box in rows:
        if box is None or len(box) != 4 or not isinstance(value, str):
            continue
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in box):
            continue
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        text = unicodedata.normalize("NFKC", value).strip()
        if text:
            parts.append((text, tuple(box)))
    # Components prevent a tall/merged OCR box from silently bridging two rows.
    pending = sorted(parts, key=lambda p: (p[1][1], p[1][0]))
    result = []
    while pending:
        line = [pending.pop(0)]
        for _, ref_box in line:
            neighbors = [p for p in pending if _same_line(ref_box, p[1])]
            line.extend(neighbors)
            pending = [p for p in pending if p not in neighbors]
        if any(not _same_line(a, b) for _, a in line for _, b in line):
            continue
        pair = _parse_cells([text for text, _ in sorted(line, key=lambda p: p[1][0])])
        if pair:
            result.append(pair)
    return result


def record_ocr_fields(evidence):
    """Extract transcription items from a sequence of model.Evidence records."""
    return extract_pairs((row.value, row.raw_score, row.box) for row in evidence if row.expert == "ocr")
