"""Nhận và lưu chi tiết có bằng chứng của một triệu chứng đã xác định."""

import re

from nlp_text import TextView, search_view


_HEAD_LOCATION = re.compile(
    r"\b(?:(?P<temples>(?:ca )?(?:hai|2) ben (?:vung )?thai duong|(?:vung )?thai duong (?:ca )?(?:hai|2) ben)|"
    r"(?P<both_head>(?:ca )?(?:hai|2) ben dau)|(?P<whole_head>ca dau)|"
    r"(?P<both>(?:ca )?(?:hai|2) ben)|(?P<side>ben trai|ben phai|mot ben|nua dau)|"
    r"(?P<site>thai duong|tran|sau gay))\b"
)
_LOCATIONS = {
    "temples": "hai bên thái dương", "both_head": "hai bên đầu", "whole_head": "cả đầu", "both": "hai bên",
}
_SITES = {"thai duong": "thái dương", "tran": "trán", "sau gay": "sau gáy",
          "ben trai": "bên trái", "ben phai": "bên phải", "mot ben": "một bên", "nua dau": "nửa đầu"}
_EPISODE_VALUE = r"(?P<value>(?:\d+|mot|hai|ba|bon|nam|sau|bay|tam|chin|vai|may) (?:giay|phut|gio|tieng)|mot chut)"
_EPISODE_FRAME = (r"(?:(?:moi (?:lan|con)(?: (?:bi )?(?:dau|nhuc))?|"
                  r"keo dai|(?:dau|nhuc)(?: keo dai)?) )?(?:chi |khoang |chung |duoc ){0,2}")
_EPISODE_END = r"(?: (?:roi (?:thoi|het)|thoi))?"
_EXPLICIT_EPISODE = re.compile(
    rf"\bmoi (?:lan|con)(?: (?:bi )?(?:dau|nhuc))?(?: keo dai)?"
    rf" (?:chi |khoang |chung |duoc ){{0,2}}{_EPISODE_VALUE}{_EPISODE_END}\b"
)
_NEGATED = re.compile(r"\b(?:khong|chang|chua)(?: (?:phai|bi|dau|thay|co|he))*\s*$")
_FREQUENCY = re.compile(r"\b(?:(?:\d+|mot|hai|ba|bon|nam|vai) lan moi (?:ngay|tuan)|tung con|lau lau|thinh thoang)\b")
_ABDOMINAL_REGIONS = (
    (r"\b(?:ha vi|(?:vung )?(?:bung )?duoi)(?: o)? ben phai\b|\bben phai (?:o )?(?:vung )?bung duoi\b", "bụng dưới bên phải"),
    (r"\b(?:tren ron|thuong vi)\b", "trên rốn"),
    (r"\b(?:quanh|qanh|vung) ron\b", "quanh rốn"),
    (r"\b(?:duoi ron|bung duoi|ha vi)\b", "bụng dưới"),
)
_FREQUENCY_ANSWER = re.compile(r"(?:luc co luc khong|luc dau luc khong|thinh thoang|lau lau|lien tuc|thuong xuyen)")
_SEVERITY_ANSWER = re.compile(
    r"(?:muc do |muc )?(?:chi |hoi |rat )?(?:(?:dau|nhuc|kho chiu) )?"
    r"(?P<degree>du|du doi|nang|nhe|vua|it)(?: lam| qua| thoi| mot chut)?"
)


def _clean_view(text):
    return search_view(TextView.from_text(text).sub(r"\s+", " "))


def _surface(text, view, match, group=0):
    start, end = view.span(*match.span(group))
    return text[start:end]


def headache_location(text, *, standalone=False):
    view = _clean_view(text)
    value = re.sub(r"\s+(?:a|nha|nhe|nghen|thoi)$", "", view.text.strip(" .,!?…"))
    if standalone and not re.fullmatch(
            r"(?:(?:dau|nhuc|nhoi) )?(?:o )?(?:vung )?(?:" + _HEAD_LOCATION.pattern + r")", value):
        return None
    for match in reversed(list(_HEAD_LOCATION.finditer(view.text))):
        if not _NEGATED.search(view.text[:match.start()]):
            label = _LOCATIONS.get(match.lastgroup) or _SITES[match[0]]
            return label, _surface(text, view, match)
    return None


def headache_sides(location):
    if location.startswith(("hai bên", "cả đầu")):
        return "hai bên", None
    if location in {"bên trái", "bên phải"}:
        return "một bên", location.removeprefix("bên ")
    if location in {"một bên", "nửa đầu"}:
        return "một bên", None
    return None, None


def abdominal_location(text, *, standalone=False):
    view = _clean_view(text)
    value = re.sub(r"\s+(?:a|nha|nhe|nghen|thoi)$", "", view.text.strip(" .,!?…"))
    for pattern, label in _ABDOMINAL_REGIONS:
        match = re.search(pattern, value)
        if not match or _NEGATED.search(value[:match.start()]):
            continue
        if standalone and (not re.fullmatch(r"\s*(?:(?:dau|tuc) )?(?:o )?(?:vung )?", value[:match.start()])
                           or value[match.end():]):
            continue
        offset = len(view.text) - len(view.text.lstrip(" .,!?…"))
        span = view.span(match.start() + offset, match.end() + offset)
        if span:
            return label, text[slice(*span)]
    return None


def episode_length(text, *, answer=False):
    view = _clean_view(text)
    match = (_EXPLICIT_EPISODE.search(view.text) if not answer else
             re.search(rf"^\s*{_EPISODE_FRAME}(?:keo dai )?{_EPISODE_VALUE}{_EPISODE_END}"
                       r"(?: (?:a|nhe|nha|nghen))?[\s.!?…]*$", view.text))
    if match is None or _NEGATED.search(view.text[:match.start()]):
        return None
    evidence = _surface(text, view, match, "value")
    return evidence, evidence


def stated_frequency(text, *, standalone=False):
    view = _clean_view(text)
    if standalone:
        value = re.sub(r"\s+(?:a|nha|nhe|nghen|thoi)$", "", view.text.strip(" .,!?…"))
        if _FREQUENCY_ANSWER.fullmatch(value):
            start = len(view.text) - len(view.text.lstrip(" .,!?…"))
            span = view.span(start, start + len(value))
            if span:
                evidence = text[slice(*span)]
                return evidence, evidence
    match = _FREQUENCY.fullmatch(view.text.strip()) if standalone else _FREQUENCY.search(view.text)
    if match is None:
        return None
    if standalone:
        view = view.slice(len(view.text) - len(view.text.lstrip()))
    evidence = _surface(text, view, match)
    return evidence, evidence


def stated_severity(text):
    view = _clean_view(text)
    phrase = view.text.strip(" .,!?…")
    if match := _SEVERITY_ANSWER.fullmatch(phrase):
        degree = match["degree"]
        level = "high" if degree in {"du", "du doi", "nang"} else "moderate" if degree == "vua" else "low"
        return level, text.strip(" .,!?…")
    if re.fullmatch(r"(?:chi |cung )?(?:hoi(?: hoi)?|nhe)(?: (?:dau|nhuc|kho chiu))?(?: thoi| mot chut)?", phrase):
        return "low", text.strip(" .,!?…")
    return None


def store_slots(fact, values, turn):
    """Giữ nguyên văn đoạn chứng cứ bên cạnh giá trị hiển thị."""
    for key, (value, evidence) in values.items():
        if fact.get(key) != value or key not in fact.get("slot_evidence", {}):
            fact[key] = value
            fact["slot_evidence"] = {**fact.get("slot_evidence", {}), key: {"text": evidence, "turn": turn}}
