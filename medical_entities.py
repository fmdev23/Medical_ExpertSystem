"""Recognize explicit medical terms without turning them into patient facts."""
from functools import lru_cache
import re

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
                matches.append({"code": code, "entity_type": kind, "span": span, "normalized_span": match.span(),
                                "evidence": text[slice(*span)], "method": "terminology",
                                "confidence": None, "context": "mention_only"})
    selected = []
    for item in sorted(matches, key=lambda m: (-(m["span"][1] - m["span"][0]), m["span"][0], m["code"])):
        start, end = item["span"]
        if not any(start < old["span"][1] and old["span"][0] < end and old["entity_type"] == item["entity_type"]
                   for old in selected):
            selected.append(item)
    return sorted(selected, key=lambda m: m["span"])
