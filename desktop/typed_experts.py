"""Automatically select an expert for one visual subquestion and write its typed result."""
from dataclasses import dataclass
import re
import time
import unicodedata


BRANCHES = ("herb163", "tcmp", "tongue", "detection", "fruit", "acupoint", "ocr")
NAME_EXPERTS = ("herb163", "tcmp", "fruit")
TONGUE_NAMES = {
    "齿痕": r"齿痕|齿印|齿痕状|齿压痕|牙印|牙痕|tooth\s*marks?",
    "裂纹": r"裂纹|裂沟|沟裂|裂痕|裂隙|fissures?|cracks?",
    "红点": r"红点|红色[斑点]|点刺|红刺|red\s*(?:dots?|spots?)",
}
# Point names, laterality and identifiers are those of the installed five-point atlas.
POINT_NAMES = {
    "素髎": r"素髎|(?:GV|DU)\s*[- ]?25\b",
    "水沟": r"水沟|人中|(?:GV|DU)\s*[- ]?26\b",
    "承浆": r"承浆|(?:CV|RN)\s*[- ]?24\b",
    "地仓": r"地仓|ST\s*[- ]?4\b",
}


def mentions(pattern, text):
    return bool(re.search(pattern, text, re.I))


def clean(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"(?:不要|无需|不用|不需要|请勿|勿)(?:再|额外|给出|提供|写出)?(?:任何)?(?:解释|理由|说明|分析|推理|画框)", "", text)


@dataclass(frozen=True)
class Contract:
    kind: str
    domains: tuple


def classify_request(question):
    q = clean(question)
    if mentions(r"为什么|为何|如何|解释|理由|作何判断|分析|功效|诊断|治疗|病因|怎么服|用药建议|\b(?:explain|why)\b", q):
        return Contract("open", BRANCHES)
    if mentions(r"穴位|腧穴|穴点|头模|经穴|acupoint|" + "|".join(POINT_NAMES.values()), q):
        return Contract("points", ("acupoint",))
    if mentions(r"舌体|舌头|舌面|舌象|舌苔|舌质|舌缘|tongue|" + "|".join(TONGUE_NAMES.values()), q):
        return Contract("attributes", ("tongue",))
    if mentions(r"处方|处方笺|调剂单|标签|文字|抄录|抄写|转录|誊写|转写|票据|打印|剂量|用量|药单|药签|药袋|药笺|药方|清单|OCR|prescription|transcrib", q):
        return Contract("transcription", ("ocr",))
    detect = mentions(r"实例|检测|定位框|边界框|包围框|方框|矩形框|画框|框出|框选|框住|圈出|逐(?:个|枚|一)|坐标|标出.*位置|位置.*(?:药材|饮片)|bounding|\bboxes?\b", q)
    count = mentions(r"数量|有[几多](?:个|枚|粒|块|片|少)|数一数|数数|\bcount\b", q)
    if detect or count:
        only_count = count and not mentions(r"框|坐标|位置|名称|药名|\bbox|\bnames?\b", q)
        return Contract("count" if only_count else "boxes", ("detection",))
    if mentions(r"果实|种子|籽实|籽粒|果核|种仁|果类|seed|fruit", q):
        return Contract("name", ("fruit",))
    if mentions(r"植物|植株|花卉|野花|原植物|学名|拉丁双名|plant|botanical", q):
        return Contract("name", ("tcmp",))
    if mentions(r"药材|饮片|中药名|药名|草药|中药|药物|herbal|materia medica", q):
        return Contract("name", ("herb163", "fruit"))
    if mentions(r"名称|种名|品种|叫什么|辨认.*标本|识别.*标本|鉴别.*标本|\b(?:name|identify|species)\b", q):
        return Contract("name", NAME_EXPERTS)
    return Contract("open", BRANCHES)


def request_domains(question):
    """Return domains capable of providing the requested type, with no image or oracle input."""
    return classify_request(question).domains


def axis_convention(text):
    if mentions(r"(?:相对|以|在|按|基于)?(?:各自|每张|每个|本|该|所在)(?:的)?(?:照片|图片|子图|面板)|子图(?:内|坐标)|面板(?:内|坐标)|局部坐标|局部归一化|local (?:image|panel|coordinates?)", text):
        return "local"
    if mentions(r"整[幅张个](?:的)?(?:拼图|合图|大图|画面|图像|图片|画布)|全图(?:的)?(?:左上|归一|像素|坐标)|全局坐标|完整画布|原始画布|whole (?:canvas|composite)|full canvas", text):
        return "canvas"
    return None


def coordinate_values(values, question, inherited, crop, canvas_size, image_size):
    frame = axis_convention(question) or axis_convention(inherited) or "local"
    instructions = question + "\n" + inherited
    if frame == "canvas":
        if crop is None or canvas_size is None:
            raise ValueError("Canvas-relative coordinates require the binding rectangle and original size.")
        left, top, right, bottom = crop
        w, h = canvas_size
        normalized = [((left + n * (right-left)) / w if i % 2 == 0 else (top + n * (bottom-top)) / h)
                      for i, n in enumerate(values)]
        size = canvas_size
    else:
        normalized = list(values)
        size = image_size
    if mentions(r"(?:0\s*[-–~至到,]\s*1000|千分(?:位|比|坐标))", instructions):
        return [round(1000*n) for n in normalized]
    if mentions(r"(?:像素(?:坐标|值)|以像素|单位.{0,4}像素|pixel (?:coordinates?|units?))", instructions) and not mentions(r"归一|normali", instructions):
        return [round(n*size[i%2]) for i,n in enumerate(normalized)]
    return normalized


def target_points(question, observations):
    q = clean(question)
    names = [name for name, pattern in POINT_NAMES.items() if mentions(pattern, q)]
    if not names:
        if not mentions(r"所有|全部|哪些|各个|每个|全套|所有可见|\ball\b", q):
            return []
        return observations
    found = []
    for obs in observations:
        if not any(name in obs["value"] for name in names):
            continue
        if "地仓" in obs["value"]:
            # Directions in instructions like “左右按受试者自身” do not request both points.
            left = mentions(r"(?:左(?:侧|边|方)?(?:的)?[\s（(]*(?:地仓|ST\s*[- ]?4)|(?:地仓|ST\s*[- ]?4)[\s（(]*(?:的)?左(?:侧|边)?|left\s+(?:ST\s*4|dicang))", q)
            right = mentions(r"(?:右(?:侧|边|方)?(?:的)?[\s（(]*(?:地仓|ST\s*[- ]?4)|(?:地仓|ST\s*[- ]?4)[\s（(]*(?:的)?右(?:侧|边)?|right\s+(?:ST\s*4|dicang))", q)
            if (left or right) and not mentions(r"左右(?:两?侧)?(?:的)?地仓|双侧(?:的)?地仓", q):
                if obs["value"].startswith("左") and not left or obs["value"].startswith("右") and not right:
                    continue
        found.append(obs)
    return found


def transcribe(question, observations):
    from prescription_fields import extract_pairs
    q = clean(question)
    raw = [e["value"] for e in observations]
    if mentions(r"全文|所有文字|全部文字|原文|逐字|所有文本|\bverbatim\b", q) and not mentions(r"剂量|用量|药名|药材名", q):
        return raw or None
    fields = extract_pairs((e["value"],e["raw_score"],e["box"]) for e in observations)
    if not fields:
        return None
    focused = [row for row in fields if row["name"] in q]
    if len(focused)==1 and mentions(r"剂量|用量|几克|多少克|多少毫克|用多少", q) and not mentions(r"逐行|依次|药名|各味|所有",q):
        return focused[0]["quantity"] + focused[0]["unit"]
    if mentions(r"(?:只|仅)(?:需|要|写出|列出|抄录|转写|给出|返回|填)?(?:各味|所有)?(?:药名|名称)",q) and not mentions(r"剂量|用量",q):
        return [f["name"] for f in fields]
    return [f["name"]+f["quantity"]+f["unit"] for f in fields]


def fill_field(kind, question, observations, coordinate_question, crop, canvas_size, image_size):
    if not observations:
        return None
    if kind == "name":
        return max(observations, key=lambda e:e["weight"])["value"]
    if kind == "transcription":
        return transcribe(question, observations)
    if kind == "count":
        return len(observations)
    if kind == "attributes":
        targets = [name for name, pat in TONGUE_NAMES.items() if mentions(pat,question)]
        if not targets and mentions(r"特征|外观属性|全部|哪些",question):
            targets = [e["value"] for e in observations]
        values = {e["value"]:("有" if e["above_threshold"] else "无") for e in observations
                  if e["value"] in targets and isinstance(e.get("above_threshold"),bool)}
        return next(iter(values.values())) if len(targets)==1 and len(values)==1 else (values or None)
    def coords(values):
        return coordinate_values(values,question,coordinate_question,crop,canvas_size,image_size)
    if kind == "boxes":
        return [{"name":e["value"],"box":coords(e["box"])} for e in observations if e.get("box")]
    if kind == "points":
        points = target_points(question,observations)
        values = {e["value"]:coords(e["box"][:2]) for e in points if e.get("box")}
        return next(iter(values.values())) if len(values)==1 else (values or None)
    raise ValueError(f"Unrecognised output type {kind}")
