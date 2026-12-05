"""Recognize explicit medical terms without turning them into patient facts."""
from functools import lru_cache
import re

from nlp import TEMPERATURE_READING
from nlp_text import TextView, search_key, search_view


EXPLICIT_TERMS = {
    "DISEASE": {"pneumonia": ("viêm phổi",), "diabetes": ("tiểu đường", "đái tháo đường"),
                "hypertension": ("tăng huyết áp",)},
    "BODY_PART": {"chest": ("ngực",), "throat": ("họng",), "abdomen": ("bụng",), "back": ("lưng",)},
    "TEST": {"pcr": ("xét nghiệm pcr",), "blood_test": ("xét nghiệm máu",),
             "blood_glucose": ("đo đường huyết",), "ultrasound": ("siêu âm",)},
    "MEDICATION": {"paracetamol": ("paracetamol", "acetaminophen"), "ibuprofen": ("ibuprofen",),
                   "antibiotic": ("kháng sinh",)},
    "MEDICAL_HISTORY": {"medical_history": ("tiền sử",)},
    "RISK_FACTOR": {"smoking": ("hút thuốc lá", "hút thuốc"), "alcohol": ("uống nhiều rượu",)},
}

READINGS = {
    "blood_pressure": re.compile(r"\bhuyet ap\b(?:\s+(?:toi|tui|minh|do|duoc|la)){0,5}"
                                 r"\s+(?P<value>\d{2,3}\s*/\s*\d{2,3}\s*mmhg)\b"),
    "blood_glucose": re.compile(r"\b(?:duong huyet|duong mau)\b(?:\s+(?:toi|tui|minh|do|duoc|la)){0,5}"
                                r"\s+(?P<value>\d{1,3}(?:[.,]\d+)?\s*(?:mg/dl|mmol/l))\b"),
}


@lru_cache(maxsize=1)
def patterns():
    from chatbot import reported_definitions
    candidates = [(kind, code, search_key(alias)) for kind, codes in EXPLICIT_TERMS.items()
                  for code, aliases in codes.items() for alias in aliases]
    candidates += [("DISEASE", code, search_key(alias)) for code, definition in reported_definitions().items()
                   for alias in definition["aliases"]]
    return [(kind, code, re.compile(rf"(?<!\w){re.escape(key)}(?!\w)")) for kind, code, key in candidates]


def find_entities(text):
    view = search_view(TextView.from_text(text).sub(r"\s+", " "))
    matches = []
    for kind, code, pattern in patterns():
        for match in pattern.finditer(view.text):
            span = view.span(*match.span())
            if span:
                literal = text[slice(*span)]
                if code == "throat" and TextView.from_text(literal).text == "hông":
                    continue
                matches.append({"code": code, "entity_type": kind, "span": span, "normalized_span": match.span(),
                                "evidence": literal, "method": "terminology",
                                "confidence": None, "context": "mention_only"})
    for code, pattern in {"temperature": TEMPERATURE_READING, **READINGS}.items():
        for match in pattern.finditer(view.text):
            offsets = (match.start(1), match.end()) if code == "temperature" else match.span("value")
            if span := view.span(*offsets):
                matches.append({"code": code, "entity_type": "MEASUREMENT", "span": span, "normalized_span": offsets,
                                "evidence": text[slice(*span)], "method": "measurement_rule",
                                "confidence": None, "context": "mention_only"})
    selected = []
    for item in sorted(matches, key=lambda m: (-(m["span"][1] - m["span"][0]), m["span"][0], m["code"])):
        start, end = item["span"]
        if not any(start < old["span"][1] and old["span"][0] < end and old["entity_type"] == item["entity_type"]
                   for old in selected):
            selected.append(item)
    return sorted(selected, key=lambda m: m["span"])


def original_annotations(report, original, entities):
    """Translate report-relative spans back to the message."""
    items = []
    for item in entities:
        span = item.get("span")
        if span and report.offsets:
            span = report.span(*span)
        if span:
            items.append({**item, "span": span, "evidence": original[slice(*span)]})
    return items


def report_entities(report, original, extraction, *, other=False):
    """Keep every observed mention, including other people and older observations."""
    entities = find_entities(report.text)
    for item in entities:
        item["experiencer"] = "other" if other else "unknown"
    entities.extend(extraction.get("all_mentions", extraction.get("mentions", ())))
    return original_annotations(report, original, entities)
