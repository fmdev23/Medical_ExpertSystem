"""One chat flow: conservative extraction, contextual intents and sourced guidance."""
import copy
import json
import re
from functools import lru_cache
from pathlib import Path
from time import monotonic

from conversation import (ACTIVE_REPORTS, FACT_STATE_LABELS, age_scope, condition_terms,
                          dialogue_phrase, record_progress, reported_condition_views, short_answer_state, visible_fact_items)
from knowledge_base import medquad_reference
from nlp import (
    DIFFICULTY_SWALLOWING, SWALLOWING_DIFFICULTY, SWALLOWING_PAIN, UNFINISHED_RECOVERY, before_unverified_cause, extract_symptoms_with_context, factual_text, fold_assertions, fold_text, format_temperature, measured_temperature,
    UNKNOWN_ONSET, symptom_language_candidates, symptoms_to_vietnamese, visible_symptom_codes,
)
from symptom_slots import abdominal_location, episode_length, headache_location, headache_sides, stated_frequency, stated_severity, store_slots

FIELDS={"present":"confirmed","absent":"denied","resolved":"resolved","unknown":"unknown"}
MENTAL_CONTEXT_SIGNS = {"anxiety", "restlessness", "mood_swings", "fatigue"}
ASSESSMENT_QUESTIONS = {"assessment_reason", "assessment_model", "assessment_certainty", "assessment_learning"}
INFORMATIONAL_INTENTS = {"information", "about", "thanks", "summary", "context_reason",
                         "interview_help", "alternatives"} | ASSESSMENT_QUESTIONS


@lru_cache(maxsize=1)
def guidance_data():
    return json.loads((Path(__file__).parent / "knowledge_base/patient_guidance.json").read_text("utf-8"))


def guidance():
    return guidance_data()["topics"]


def assessment_paths():
    return guidance_data()["assessment_paths"]


def reported_definitions():
    return guidance_data()["reported_conditions"]


def current_report(conv, *, include_changed=False):
    records = conv.get("reported_conditions", {})
    candidates = [(code, item) for code, item in records.items()
                  if item["state"] in ACTIVE_REPORTS or (include_changed and item["turn"] == conv["turn_count"])]
    return max(candidates, key=lambda pair: (pair[1]["turn"],
                 pair[1]["state"] in {"test_positive", "clinician_reported"}), default=(None, None))


def _profile_matches(profile, choices):
    return any(profile.get(field) in values for field, values in choices.items())


def contextual_assessment(conv, excluded=()):
    """Match and rank sourced patterns from current facts, independent of turn order."""
    profile = conv["profile"]
    age = profile.get("age")
    scope = age_scope(profile)
    adult = scope == "adult"
    present = set(conv["confirmed_symptoms"])
    topics = {code: topic for topic in guidance() for code in topic["diseases"]}
    matches = []
    interview = None
    adult_match_needs_age = False
    for rule in guidance_data()["assessment_rules"]:
        required = set(rule["required"])
        any_signs = set(rule.get("any", ()))
        profile_any = rule.get("profile_any", {})
        if not required <= present or (any_signs and not present & any_signs):
            continue
        if present.intersection(rule.get("exclude", ())) or (profile_any and not _profile_matches(profile, profile_any)):
            continue
        topic = topics.get(rule["disease"], {})
        name = rule.get("name") or topic["title"]
        sources = rule.get("sources") or [topic["url"]]
        if topic.get("comparison_url"):
            sources = [*sources, topic["comparison_url"]]
        core = required | (present & any_signs)
        signs = sorted(core | (present & set(rule.get("supporting", ()))))
        if "high_fever" in signs and "fever" in signs:
            signs.remove("fever")
        priority = bool(rule.get("priority") or _profile_matches(profile, rule.get("priority_profile", {}))
                        or (age is not None and age >= rule.get("priority_age", float("inf"))))
        if not adult:
            # Preserve the existing referral signal without applying the adult disease ranking.
            if priority:
                return {"results": [], "uncertain": True, "gap": 0, "priority": True,
                        "referral_sources": sources, "diagnosis": {"provider": "knowledge_base",
                        "status": "referral_only", "action": "same_day"}}
            if scope == "unknown" and rule["disease"] not in excluded:
                adult_match_needs_age = True
                if rule.get("question") and rule["question"]["symptom"] not in conv["facts"]:
                    interview = rule["question"]
            continue
        if not priority and rule["disease"] in excluded:
            continue
        result = {"disease": rule["disease"], "family": rule["family"], "name_vi": name, "confidence": None,
                  "score_type": "sourced_symptom_match", "review_status": "research_unvalidated",
                  "severity": "high" if priority else None, "see_doctor": True, "supporting": signs,
                  "sources": [{"name": "CDC" if "cdc.gov/" in url else "NHS", "url": url} for url in sources]}
        strength = len(required) + bool(any_signs) + bool(profile_any)
        matches.append((priority, strength, len(signs), rule, result, topic, core))
    if not matches:
        if adult_match_needs_age:
            return {"results": [], "uncertain": True, "gap": 0, "interview_question": interview,
                    "needs_age": not interview,
                    "diagnosis": {"provider": "not_requested", "status": "age_unknown"}}
        return None
    matches.sort(key=lambda match: (-match[0], -match[1], -match[2], match[3]["id"]))
    priority, _, _, rule, result, topic, _ = matches[0]
    supporting = set(result["supporting"])
    results = [result]
    families = {rule["family"]}
    for _, _, _, other, candidate, _, core in matches[1:]:
        if other["family"] in families or candidate["disease"] == result["disease"]:
            continue
        covered = supporting | ({"fever"} if "high_fever" in supporting else set())
        if core - covered:
            results.append(candidate)
            families.add(other["family"])
            supporting.update(candidate["supporting"])
    return {"results": results, "uncertain": True, "gap": 0.0, "rule": rule, "topic": topic,
            "priority": priority, "diagnosis": {"provider": "knowledge_base", "status": "shown",
                                                "pattern": rule["id"], "action": "same_day" if priority else "guidance"}}


def assess_case(conv, *, corroborate=True):
    """Use the model as corroboration within the same sourced evidence policy."""
    temperature = conv["profile"].get("temperature_c")
    if temperature is not None and temperature >= 40.6:
        return {
            "results": [], "uncertain": True, "gap": 0, "priority": True,
            "diagnosis": {"provider": "knowledge_base", "status": "shown",
                          "pattern": "high_measured_temperature", "action": "same_day"},
        }
    # A condition reported as confirmed has its own card. A report or test
    # result for one condition leaves the evidence for other patterns intact.
    excluded = {code for code, report in conv.get("reported_conditions", {}).items()
                if report["state"] in {"test_positive", "clinician_reported"}}
    inference = contextual_assessment(conv, excluded)
    if not corroborate or not inference or not inference["results"] or inference["priority"]:
        return inference
    from diagnosis import DEMO_LABELS, assess_with_model
    primary = inference["results"][0]
    if primary["disease"] in {code for code, _ in DEMO_LABELS.values()}:
        learned = assess_with_model(conv)
        candidates = learned["results"] if learned else []
        if candidates and candidates[0]["disease"] == primary["disease"]:
            primary["sources"] += candidates[0]["sources"]
            inference["diagnosis"].update(learned["diagnosis"], model_agreement=True)
    return inference


def detail_duration(text):
    """Keep ranges and colloquial units intact in answers about onset."""
    since_event = re.search(
        r"\b(?:(?:từ|tu) (?:lúc|luc) [^\W_][\w ]{0,40}?|"
        r"(?<!từ )(?<!tu )(?:(?:hôm|hom|bữa|bua) (?:qua|trước|truoc|kia)|(?:tối|toi) qua|hồi sáng|hoi sang)) "
        r"(?:đến|den|tới|toi) (?:(?:bây|bay) )?(?:giờ|gio|nay)\b",
        text, re.I,
    )
    if since_event:
        return since_event[0]
    number = r"(?:\d+|m[ộo]t|hai|ba|b[ốo]n|n[ăa]m|s[áa]u|b[ảa]y|t[áa]m|ch[íi]n|v[àa]i|m[ấa]y)"
    unit = r"(?:ng[àa]y|tu[ầa]n|th[áa]ng|gi[ờo]|ti[ếe]ng|h[ôo]m|b[ữu]a|[đd][êe]m)"
    duration = re.search(
        rf"\b({number})(?:\s*(?:[-–]|\bđến\b)\s*({number})|\s+({number}))?"
        rf"\s*({unit})(?:\s+(nay|rày|trước|truoc))?\b", text, re.I
    )
    if duration:
        first, end, spaced_end, period, ending = duration.groups()
        end = end or spaced_end
        if end and first.isdigit() and end.isdigit():
            first = f"{first}–{end}"
        elif end:
            first = f"{first} {end}"
        return " ".join(part for part in (first, period, ending) if part)
    relative = re.search(
        r"\b(?:từ (?:bữa |lúc )?(?:hôm qua|(?:sáng|trưa|chiều|tối|đêm) qua|(?:sáng|trưa|chiều|tối) nay|hôm nay|sáng|trưa|chiều|tối)|"
        r"tuần trước|tuan truoc|hổm rày|bữa giờ|bữa nay|(?:sáng|trưa|chiều|tối) nay|tối qua|đêm qua|mấy nay|nãy giờ|từ hồi sáng(?: nay)?|"
        r"(?:sáng|trưa|chiều|tối) giờ|hồi sáng(?: nay)?|(?:mới |hồi )?nãy|một lúc trước|lâu rồi)\b", text, re.I
    )
    if relative:
        return relative[0]
    relative = re.search(r"\b(?:tu (?:hoi |luc |bua )?(?:hom qua|hom nay|sang|trua|chieu|toi|dem)(?: nay| qua)?|"
                         r"may nay|nay gio|hom ray|bua gio|(?:sang|trua|chieu|toi) (?:gio|nay)|hoi sang(?: nay)?|"
                         r"(?:moi|hoi) nay|mot luc truoc|lau roi)\b", fold_text(text))
    return relative[0] if relative else None


CIRCUMSTANCE = r"(?:ch[ỉi] )?(?:khi|l[úu]c) [^\W_][\w ]{0,49}"
ACTIVITY = r"(?:(?:khi|l[úu]c) )?(?:đang|dang) [^\W_][\w ]{0,49}"
EVENT_LINK = r"\s+(?:thì|thi)\s+"
WAKE_FRAME = re.compile(r"\b(?:(s[áa]ng(?: nay)?) )?"
                        r"(?:v[ừu]a |m[ớo]i )?((?:th[ứu]c|t[ỉi]nh|ng[ủu]) d[ậa]y)\b", re.I)
IMPACT_STATEMENT = re.compile(
    r"\b(?:(?:khong|hong|chang) (?:bi )?anh huong(?: (?:nhieu|lam|dang ke|may))?|"
    r"(?:bi )?anh huong (?:it|nhe|nhieu|rat nhieu))\b"
)


def activity_frame(text):
    """Return the activity and event in a clause headed by an ongoing action."""
    parts = re.split(EVENT_LINK, text.strip(), maxsplit=1, flags=re.I)
    if len(parts) == 2 and re.fullmatch(ACTIVITY, parts[0], re.I):
        return parts
    return None


def duration_answer(text):
    """Read a standalone time answer and keep a separate circumstance out of the time slot."""
    parts = re.split(r"\s*[,;]\s*", text.strip(" .!?…"), maxsplit=1)
    circumstance = None
    if len(parts) == 2:
        if re.fullmatch(CIRCUMSTANCE, dialogue_phrase(parts[1])):
            text, circumstance = parts
        elif re.fullmatch(CIRCUMSTANCE, dialogue_phrase(parts[0])):
            circumstance, text = parts
        elif (frame := activity_frame(parts[1])) and re.fullmatch(
                r"(?:(?:moi|bat dau) )?(?:thay|bi|cam thay) (?:vay|the|nhu vay|nhu the|cai do)",
                dialogue_phrase(frame[1])):
            text, circumstance = parts[0], frame[0]
    text = re.sub(r"^(?:không|khong|hổng|hong) (?:nhớ|nho) (?:chính xác|chinh xac),\s*"
                  r"(?:chỉ|chi) (?:biết|biet) (?:là|la) ", "", text, flags=re.I)
    if not (duration := detail_duration(text)):
        return None
    time = re.sub(r"\s*[-–]\s*", " ", dialogue_phrase(duration))
    answer = re.sub(r"\s*[-–]\s*", " ", dialogue_phrase(text))
    if re.fullmatch(r"(?:moi (?:bi |co |bat dau )?|chac (?:khoang )?|khoang |chung |co |duoc |da |ke tu |tu )?" + re.escape(time)
                    + r"(?: roi| nay| do| toi gio| den gio| toi bay gio| toi nay| van con|"
                    r" moi (?:co|bi|bat dau(?: (?:dau|nhuc))?))?", answer):
        return duration, circumstance
    return None


def duration_kind(value):
    """Distinguish elapsed time from a point in time in the legacy duration field."""
    folded = fold_text(value)
    return "elapsed" if re.match(
        r"^(?:\d+|mot|hai|ba|bon|nam|sau|bay|tam|chin|vai|may)\b", folded
    ) and not folded.endswith(" truoc") else "onset"


def onset_target(conv, pending):
    active = visible_symptom_codes(conv["confirmed_symptoms"])
    target = "abdominal_pain" if pending.get("field") == "abdominal_duration" else pending.get("target_symptom")
    if target in active:
        return target
    if not target and len(active) == 1:
        return active[0]
    return None


_RECENT_ONSET = re.compile(r"(?:(?:toi|tui|minh|em) )?(?:moi|vua)(?: moi)?(?: (?:bi|co|thay|bat dau))? (?:day|gan day|hom nay)")
_ANSWER_FRAME = re.compile(r"(?:(?:da|u|a|nho ra (?:roi|la)|toi nho la|tui nho la)[, ]+)*")
_ANSWER_TAIL = re.compile(r"(?:[, ]+(?:thoi|a|nha|nhe|nghen|do|vay))?[ .!?]*")


def recent_onset(text):
    return bool(_RECENT_ONSET.fullmatch(dialogue_phrase(text)))


def _pending_value(text, field, target):
    if field in {"onset", "duration"}:
        if field == "onset" and recent_onset(text):
            return text.strip(" .!?…"), "onset"
        if timing := duration_answer(text):
            kind = duration_kind(timing[0])
            if field == "onset" or kind == "elapsed":
                return timing[0], kind
    elif field == "presence":
        status = short_answer_state(text)
        if not status and re.fullmatch(r"(?:khong|hong)[, ]+(?:(?:tui|toi|minh|em) )?"
                                       r"(?:khong|hong) (?:he )?(?:co|bi)(?: dau)?", dialogue_phrase(text)):
            status = "denied"
        if status:
            return next(state for state, key in FIELDS.items() if key == status), None
    else:
        parsers = {"episode_duration": lambda value: episode_length(value, answer=True),
                   "frequency": lambda value: stated_frequency(value, standalone=True), "severity": stated_severity,
                   "location": {"headache": lambda value: headache_location(value, standalone=True),
                                "abdominal_pain": lambda value: abdominal_location(value, standalone=True)}.get(target)}
        if (parser := parsers.get(field)) and (checked := parser(text)):
            return checked[0], None
    return None


def _pending_excerpt(text, excerpt, field, target):
    if not excerpt or text.count(excerpt) != 1:
        return None
    start = text.index(excerpt)
    if (_ANSWER_FRAME.fullmatch(fold_assertions(text[:start]))
            and _ANSWER_TAIL.fullmatch(fold_assertions(text[start + len(excerpt):]))):
        return _pending_value(excerpt, field, target)
    return None


def resolve_question_answer(text, context, proposal):
    """Bind only typed answers to the question and symptom actually asked."""
    if not context or context["status"] != "active" or not context["target"] or factual_text(text) != text:
        return None
    field, target = context["field"], context["target"]
    surface = text.strip(" .!?…")
    answer = (proposal or {}).get("answer", {})
    indirect = None
    if answer.get("question_id") == context["id"] and answer.get("field") == field:
        value, evidence = answer.get("value", ""), answer.get("evidence", "")
        if value and value in evidence and text.count(evidence) == 1:
            from_evidence = _pending_excerpt(text, evidence, field, target)
            from_value = _pending_excerpt(text, value, field, target)
            if not (from_evidence and from_value and from_evidence != from_value):
                indirect = from_evidence or from_value
    direct = _pending_value(surface, field, target)
    if direct and indirect and direct != indirect:
        indirect = None
    if result := direct or indirect:
        return {"field": field, "target": target, "value": result[0], "time_kind": result[1],
                "evidence": surface if direct else answer["evidence"], "source": "local" if direct else "semantic",
                "corroborated": bool(direct and indirect)}
    return None


def joint_question_answer(text, context, proposal):
    """An initial answer clause may be followed by a separate report in the same turn."""
    first, *rest = re.split(r"[,;.!]\s+|\s+(?=(?:mà|nhưng|còn)\s)", text.strip(), maxsplit=1, flags=re.I)
    if not rest or not first or context["field"] in {"presence", "age", "temperature_c"}:
        return None
    local = resolve_question_answer(first, context, None)
    if local:
        return local
    # The provider's quotation must itself be scoped to the initial answer clause.
    candidate = (proposal or {}).get("answer", {})
    if candidate.get("evidence") and candidate["evidence"] in first:
        return resolve_question_answer(first, context, proposal)
    return None


def store_question_detail(conv, answer):
    code, field = answer["target"], answer["field"]
    fact = conv["facts"].get(code, {})
    if fact.get("state") != "present":
        return False
    key = {"onset": "duration", "duration": "elapsed_duration"}.get(field, field)
    store_slots(fact, {key: (answer["value"], answer["evidence"])}, conv["turn_count"])
    if field == "onset":
        fact["time_kind"] = answer["time_kind"]
        if code == "abdominal_pain":
            conv["profile"]["abdominal_duration"] = answer["value"]
    if field == "location" and code == "abdominal_pain":
        conv["profile"]["abdominal_location"] = answer["value"]
    return True


def question_answer_reply(answer):
    labels = {"onset": "mốc bắt đầu", "duration": "thời gian kéo dài", "episode_duration": "thời lượng mỗi cơn",
              "location": "vị trí", "frequency": "tần suất", "severity": "mức độ"}
    state = symptoms_to_vietnamese([answer["target"]])[0].lower()
    value = answer["value"]
    if answer["field"] == "presence":
        return f"Mình ghi nhận câu trả lời của bạn: {FACT_STATE_LABELS[value].lower()} {state}."
    if answer["field"] == "severity":
        value = {"high": "nặng", "low": "nhẹ", "moderate": "vừa"}[value]
    return f"Mình ghi nhận {labels[answer['field']]} của {state} là “{value}”."


def onset_correction(text, conv=None):
    """Nhận cấu trúc sửa mốc. Khi có phiên, chỉ chọn đích duy nhất khớp mốc cũ."""
    match = re.fullmatch(r"(?:(?:à|a)\s*,?\s+)?(?:không|khong|hổng) (?:phải|phai) ([^,;]+)[,;]\s*(?:mà )?(.+)",
                         text.strip(), re.I)
    if not match or not (old := duration_answer(match[1])) or not (new := duration_answer(match[2])):
        return None
    if conv is None:
        return None, new
    old_key = re.escape(fold_text(old[0]))
    candidates = [code for code in visible_symptom_codes(conv["confirmed_symptoms"])
                  if re.search(rf"\b{old_key}\b", fold_text(conv["facts"][code].get("duration", "")))]
    return (candidates[0] if len(candidates) == 1 else None), new


def episode_answer(text):
    """Keep a repeat episode and an eating-related circumstance separate from onset."""
    phrase = dialogue_phrase(text)
    if re.fullmatch(r"(?:(?:truoc (?:khi )?an|luc chua an) (?:thi )?(?:binh thuong|chua (?:bi |thay )?dau),?\s+)?"
                    r"(?:an xong|sau (?:khi an|bua an)) (?:thi )?(?:moi )?(?:bi|thay|cam thay)(?: (?:dau|vay|the))?", phrase):
        return {"circumstance": "sau khi ăn"}
    past = re.fullmatch(r"(.+?) (?:th[ìi] )?c[ũu]ng (?:b[ịi]|c[óo])(?: r[ồo]i)?",
                        text.strip(" .!…"), re.I)
    if past and re.fullmatch(r"(?:hom|bua|dem|toi|sang)(?: hom)? (?:qua|kia)", dialogue_phrase(past[1])):
        return {"prior_episode": past[1]}
    episodes = re.fullmatch(
        r"(.+?) (?:th[ìi] )?(?:c[óo]|b[ịi])(?: (?:m[ộo]t|1) (?:l[ầa]n|c[ơo]n))?[,;] *(?:r[ồo]i )?"
        r"(.+?) (?:th[ìi] )?(?:l[ạa]i b[ịi]|b[ịi] l[ạa]i|t[áa]i ph[áa]t|tr[ởo] l[ạa]i)(?: r[ồo]i)?",
        text.strip(" .!?…"), re.I
    )
    if episodes:
        first = duration_answer(episodes[1]) or (
            (episodes[1], None) if dialogue_phrase(episodes[1]) in {"hom qua", "hom kia", "bua qua", "dem qua"} else None)
        later = duration_answer(episodes[2])
        if first and later:
            return {"prior_episode": first[0], "recurrence": later[0]}
    return {}


def mentioned_topics(text):
    folded=fold_text(condition_terms(text, reported_definitions()))
    return [topic for topic in guidance() if (topic["id"] == "pharyngitis" and SWALLOWING_PAIN.search(folded)) or
            any(re.search(r"(?<!\w)"+re.escape(alias)+r"(?!\w)",folded) for alias in topic["aliases"])]


def assessment_question_intent(text):
    # Leave mixed turns with a new first-person report to the normal intake path.
    folded = fold_text(text).strip(" .!?,…")
    folded = re.sub(r"\?\s+(?:toi|tui|minh|em) (?:chi )?hoi (?:cho ro|de biet)(?: thoi)?$", "", folded)
    if re.search(r"[!?;]|(?<!\d)\.|\.(?!\d)|(?:^|,|\b(?:nhung|con)\b)\s*"
                 r"(?:toi|tui|minh|em) (?:dang|van|bi|mac|do|co(?! (?:chac|phai|the|nen)\b))\b", folded):
        return None
    phrase = re.sub(r"^(?:(?:ua|vay|da)[, ]+)+", "", dialogue_phrase(text))
    if re.match(r"(?:(?:ban|y[- ]?ai) )?(?:dang )?(?:dung|su dung) (?:mo hinh|thuat toan) (?:nao|gi)\b"
                r"|(?:bo )?du lieu uci (?:duoc )?(?:dung|ap dung)\b", phrase):
        return "assessment_model"
    if re.search(r"\b(?:ban|y[- ]?ai) (?:co )?(?:tu )?hoc (?:tu|qua) "
                 r"(?:tin nhan|(?:cuoc )?(?:chat|tro chuyen|hoi thoai))\b", phrase):
        return "assessment_learning"
    if re.search(r"\b(?:chac|bang|diem|dung|chinh xac|xac suat)\b", phrase) and (
        "%" in phrase or re.search(r"\b(?:bao nhieu phan tram|xac suat|do tin cay)\b", phrase)
    ):
        return "assessment_certainty"
    if re.match(r"(?:(?:vi sao|tai sao|sao) (?:ban|y[- ]?ai) (?:lai )?(?:noi|nghi|goi y|nhan dinh)|"
                r"(?:ban )?(?:dua (?:vao|vo)|can cu vao) (?:trieu chung|dau hieu|du kien|so do|ket qua) nao|"
                r"(?:toi|tui|minh|em) chi hoi (?:vi sao|tai sao))\b", phrase):
        return "assessment_reason"
    return None


def chat_intent(text):
    if question := assessment_question_intent(text):
        return question
    raw_text = text
    text = " ".join(re.sub(r"[,.:;]+", " ", dialogue_phrase(text)).split())
    person = r"(?:toi|tui|minh|em)"
    if re.fullmatch(rf"{person} da (?:ke|noi|chia se) (?:voi ban )?(?:nhung )?gi(?: roi)?", text):
        return "summary"
    if re.search(r"\b(?:dau hieu|trieu chung) nao (?:lam|khien) ban (?:nhan dinh|danh gia)\b", text):
        return "assessment_reason"
    if re.search(rf"\b(?:muon biet (?:co )?(?:nhung )?kha nang (?:gi|nao)|"
                 rf"(?:ban nghi|co the) {person} (?:dang )?(?:bi|mac) (?:benh )?gi)\b", text):
        return "assessment"
    if re.search(rf"\b(?:{person} (?:da )?(?:ke|noi)|tinh trang (?:cua )?{person} (?:hien tai )?co) "
                 r"(?:nhung )?(?:trieu chung|dau hieu) (?:gi|nao)\b", text):
        return "summary"
    if re.search(r"\b(?:can|nen) bo sung (?:them )?(?:thong tin|du kien|gi)\b", text):
        return "interview_help"
    if re.fullmatch(r"(?:con |co )*(?:kha nang|nguyen nhan|benh)(?: nao)? khac(?: nua)? (?:khong|hong)", text):
        return "alternatives"
    if (re.search(rf"\b(?:nhan dinh|danh gia) (?:tinh trang|trieu chung|dau hieu) (?:cua )?{person}\b", text)
            or re.search(rf"\btinh trang (?:hien tai )?(?:cua )?{person} (?:hien tai )?(?:la |thi )?(?:sao|the nao)\b", text)
            or re.search(r"\b(?:trieu chung|dau hieu) nay (?:co the )?(?:lien quan den|goi y) (?:nhung )?(?:tinh trang|benh) (?:gi|nao)\b", text)
            or re.search(rf"\b(?:ket qua|nhan dinh) .*phu hop voi {person} (?:khong|hong)$", text)):
        return "assessment"
    if re.fullmatch(r"(?:da )?(?:(?:toi|tui|minh|em) )?(?:hieu roi )?"
                    r"(?:cam on(?: ban)?(?: (?:nha(?: ban)?|nhe|da nghe(?: (?:toi|tui|minh|em))?))?|thanks|ok|duoc roi)", text):
        return "thanks"
    recap_object = (r"(?:(?:duoc )?(?:nhung )?gi|(?:nhung |cac )?(?:dieu|du kien|thong tin|trieu chung) "
                    r"(?:ma )?(?:toi|tui|minh|em) (?:vua |da |moi )?(?:ke|noi|bao))")
    if re.search(rf"\b(?:tom (?:tat|gon|luoc)|(?:ghi nhan|ghi lai|luu lai|nhac lai) {recap_object}|"
                 r"nay gio (?:toi|tui|minh|em) (?:da )?(?:ke|noi) (?:nhung )?gi|"
                 r"ban (?:hieu|nho|nghe) (?:toi|tui|minh|em) (?:da )?(?:ke|noi) (?:nhung )?(?:trieu chung|dau hieu) gi)\b", text):
        own_signs = re.search(r"\btrieu chung cua (?:chinh )?(?:toi|tui|minh|em)\b", text)
        if not re.search(r"\bla gi\b", text) and ("trieu chung cua" not in text or own_signs):
            return "summary"
    if any(term in text for term in ["nen lam gi","lam gi tiep","cham soc","can di kham","khi nao kham","uong thuoc","thuoc gi",
                                      "can di bac si","tinh sao","lam sao bay gio","gio nen sao","nen lam sao","nen lam the nao"]):
        return "care"
    if re.fullmatch(r"(?:(?:vay )?gio|bay gio) (?:nen )?(?:lam )?sao(?: day| ta| vay| ha)?|roi sao nua(?: ban)?", text):
        return "care"
    intro = r"(?:(?:vay(?: la)?|roi|the(?: thi)?|gio|bay gio|chot lai|nhu vay|tom lai|cuoi cung|rot cuoc) )*"
    intro += r"(?:(?:voi|dua vao) (?:cac |nhung )?(?:dau hieu|trieu chung|thong tin) (?:nay|do)(?: thi)? )?"
    suffix = r"(?: (?:vay|roi|day|ta|ban|ha|nhi|a|hem)){0,2}"
    question = (rf"(?:(?:{person} )?(?:(?:dang |co the )?(?:bi|bii|mac) (?:(?:benh|binh) )?(?:gi|sao)|"
                rf"co (?:van de gi|(?:sao|nguy hiem|phai (?:la )?benh gi) (?:khong|hong)))|"
                rf"(?:tinh trang|trieu chung|dau hieu) (?:cua )?{person}(?: (?:hien tai|bay gio|gio))? (?:the nao|ra sao|sao roi)|"
                rf"(?:cac |nhung )?(?:trieu chung|dau hieu) (?:nay|do)(?: co the)? (?:la|goi y) (?:benh|binh) gi)")
    # Tách phần hỏi ở cuối lời kể, kể cả khi đi sau lời bày tỏ lo lắng.
    request = r"(?:ua )?" + intro + question + suffix
    worried = rf"(?:{person} )?(?:lo(?: lang| qua)? )?(?:khong|hong|chua) (?:biet|ro) "
    if (re.fullmatch(request, text)
            or re.search(rf"(?:^| )(?:{worried}){question}(?: nua)?{suffix}$", text)
            and re.search(rf"\b{person} (?:dang |co the )?(?:bi|mac) (?:benh )?gi\b", text)):
        return "assessment"
    if re.fullmatch(rf"(?:ua )?{intro}(?:cai (?:nay|do)|(?:dau hieu|trieu chung) (?:nay|do)) "
                    rf"co (?:nguy hiem|sao) (?:khong|hong){suffix}", text):
        return "context_assessment"
    # A question about an unnamed sign differs from a first-person report followed by a question.
    if re.fullmatch(r"(?:(?:toi|tui|minh|em) (?:chi )?muon hoi )?[^,.!?;]{1,80} (?:la|goi la) (?:benh|binh) gi",
                    fold_text(raw_text).strip(" .!?,…")) and not re.search(
                        r"\b(?:toi|tui|minh|em) (?:dang |van |con )?(?:bi|mac|thay)\b", text):
        return "information"
    # A retrospective question can be the last clause of a turn with new evidence.
    if any(re.fullmatch(request, dialogue_phrase(clause))
           for clause in re.split(r"\s*(?:[,;.!?]|\b(?=vay(?: la)? [^,;.?!]+$))\s*", fold_text(raw_text), maxsplit=8)[1:]
           if clause):
        return "assessment"
    if re.fullmatch(rf"(?:{intro})(?:cuoi cung|rot cuoc|chot lai) (?:la )?(?:sao|the nao){suffix}", text):
        return "context_assessment"
    if re.fullmatch(r"(?:tom|chot) lai(?: giup (?:toi|tui|minh|em))?", text):
        return "assessment"
    if re.fullmatch(r"(?:vay )?(?:(?:cac )?(?:trieu chung|dau hieu) (?:nay|do|nay gio) "
                    r"co lien quan(?: gi)?(?: voi nhau)? (?:khong|hong)|"
                    r"(?:tai sao|vi sao|sao) lai bi nhu vay|"
                    r"(?:(?:(?:toi|tui|minh|em) )?(?:doan|nghi)(?: la)? (?:tai|vi|do) .{1,60} )?"
                    r"co phai (?:do|vi) .+ (?:khong|hong))", text):
        return "context_reason"
    if any(term in text for term in ["bi benh gi","bi binh gi","mac binh gi","co the bi gi","ket luan","chan doan","nghi benh gi"]):
        return "assessment"
    if any(term in text for term in ["la gi","khac","phan biet","co lay","nguyen nhan","trieu chung cua"]) and mentioned_topics(text):
        return "information"
    if re.search(r"\b(?:la gi|nghia la (?:gi|sao)|hoi ve|trieu chung cua)\b",text):
        return "information"
    if (re.fullmatch(r"[^!?]{2,60} co phai (?:do|vi) .+ (?:khong|hong)(?: vay)?", text)
            and not re.search(r"\b(?:toi|tui|minh|em)\b", text.split(" co phai ", 1)[0])):
        return "information"
    if text in {"ban la ai","ban lam duoc gi","co the giup gi"}:
        return "about"
    return "symptoms"


def mental_health_concern(text):
    folded = fold_text(text)
    return bool(re.search(r"\b(?:suc khoe tinh than|tam than|tram cam|roi loan lo au|hoang loan|"
                          r"lo au|lo lang|cang thang|hoang mang|tuyet vong|buon ba|ap luc tinh than)\b", folded)
                or re.search(r"\b(?:toi|tui|minh|em) (?:bi|thay minh|so minh) (?:khung|dien)\b", folded))


def focus_reply(conv, inference, focus, text):
    if focus == "mental_health":
        duration = detail_duration(text)
        if re.search(r"\b(?:het|khong con|hong con) (?:bi )?(?:lo lang|lo au|cang thang|hoang loan|buon ba)\b", fold_text(text)):
            reply = "Mình ghi nhận bạn nói những cảm giác đó đã qua. Bạn muốn bổ sung điều gì về tình trạng hiện tại?"
        elif duration and conv.get("focus") == "mental_health":
            reply = f"Mình hiểu bạn nói chuyện này đã kéo dài {duration}. Điều gì đang ảnh hưởng đến bạn nhiều nhất?"
        elif re.search(r"\b(?:kho ngu|mat ngu|tran troc|ngu khong duoc)\b", fold_text(text)):
            reply = "Mình ghi nhận giấc ngủ của bạn đang bị ảnh hưởng. Tình trạng khó ngủ bắt đầu từ khi nào?"
        elif conv.get("focus") == "mental_health":
            reply = "Mình đang theo dõi phần bạn kể về sức khỏe tinh thần. Gần đây điều này ảnh hưởng đến giấc ngủ hay sinh hoạt của bạn thế nào?"
        else:
            reply = ("Mình hiểu bạn đang nói về sức khỏe tinh thần. Bạn có thể kể điều gì đang xảy ra hoặc khiến bạn lo nhất không? "
                     "Nếu việc này kéo dài hoặc ảnh hưởng đến sinh hoạt, bạn có thể trao đổi với nhân viên y tế về sức khỏe tinh thần.")
    elif (example := re.match(r"(?:neu|gia su|vi du|chang han)\b[\s,]*(.*)", fold_text(text))) and (
        measured_temperature(example[1]) is not None
    ):
        reply = "Mình hiểu câu hỏi có đưa ra một số đo giả định."
        if (temperature := conv["profile"].get("temperature_c")) is not None:
            reply += " Phiên đang ghi nhận số đo bạn đã báo là " + format_temperature(temperature) + "."
        reply += " Nếu bạn đo lại, hãy cho mình biết số đo thực tế."
    elif conv.get("pending_question"):
        reply = ("Mình chưa hiểu ý bạn ở câu vừa rồi. Bạn có thể trả lời câu mình đang hỏi "
                 "hoặc kể tiếp điều đang làm bạn khó chịu.")
    else:
        reply = ("Mình chưa hiểu rõ điều bạn vừa nói. Bạn có thể mô tả cụ thể điều đang xảy ra, "
                 "hoặc cho biết bạn đang bổ sung thông tin cho triệu chứng nào không?")
    if inference.get("priority"):
        reply += "\n\nVề các dấu hiệu thể chất đã ghi nhận, khuyến nghị đi khám trong ngày vẫn áp dụng."
    return reply


def dialogue_reply(conv, inference, move, text, understood):
    """Answer the conversational move using the facts and question already in the session."""
    pending = conv.get("pending_question") or {}
    mental = conv.get("focus") == "mental_health"
    signs = symptoms_to_vietnamese(conv["confirmed_symptoms"])
    current = ", ".join(signs).lower()

    high_temperature = inference.get("diagnosis", {}).get("pattern") == "high_measured_temperature"
    if move == "reference":
        if pending:
            reply = "Mình đang theo dõi phần này. " + pending["text"]
        elif current:
            reply = f"Phiên đang ghi nhận {current}. Bạn muốn bổ sung hay sửa dấu hiệu nào?"
        else:
            reply = "Bạn muốn nhắc tới điều nào vừa kể?"
    elif move == "bowel":
        bowel = understood["bowel_update"]
        if bowel.get("retracted"):
            reply = "Mình để tình trạng phân lỏng là chưa rõ theo lời bạn vừa sửa. Bạn chưa đi ngoài, hay có đi nhưng phân không lỏng?"
        else:
            parts = []
            if "bowel_frequency" in bowel:
                parts.append("chưa đi ngoài" if bowel["bowel_frequency"] == "chưa đi" else "đi ngoài ít")
            if "bowel_form" in bowel:
                parts.append("phân bình thường")
            denied_loose = "diarrhea" in understood.get("denied", ())
            if denied_loose and "bowel_form" not in bowel:
                parts.append("không thấy phân lỏng")
            reply = "Mình ghi nhận bạn kể " + ", ".join(parts) + "."
            question = "Bạn có thấy phân thay đổi tính chất không, hay chỉ thay đổi số lần đi?"
            if not denied_loose and "bowel_form" not in bowel and bowel.get("bowel_frequency") == "ít":
                prior = next((m["content"] for m in reversed(conv["messages"]) if m["role"] == "bot"), "")
                if question not in prior:
                    reply += " " + question
    elif move in {"explanation", "assessment_reason"}:
        if pending and move == "explanation":
            question, mark, detail = pending["text"].partition("?")
            reason = detail.strip() or pending.get("reason") or "Chi tiết này giúp mình hiểu đúng điều bạn đang kể."
            reply = f"Mình đang hỏi **{question}{mark}** {reason} Bạn có thể nói chưa rõ nếu chưa chắc."
        elif high_temperature:
            return _assessment_reply(conv, inference, "assessment", text)
        elif inference["results"] and not mental:
            primary = inference["results"][0]
            evidence = ", ".join(symptoms_to_vietnamese(primary["supporting"])).lower()
            reply = f"Mình dựa vào {evidence} để đối chiếu nhóm **{primary['name_vi']}**. Đây là khả năng để xem xét thêm."
            if inference["diagnosis"].get("model_agreement"):
                reply += " Mô hình DDXPlus nghiên cứu cũng xếp cùng nhóm khi nhận các dữ kiện bạn đã kể."
            reply += "\n\n" + " · ".join(f"[{source['name']}]({source['url']})" for source in primary["sources"])
        elif move == "assessment_reason" and current:
            reply = (f"Mình dựa vào các dấu hiệu bạn đã kể: {current}. "
                     "Những dấu hiệu này chưa đủ đặc hiệu để xác định nguyên nhân.")
        else:
            reply = ("Mình đang làm rõ điều khiến bạn lo về sức khỏe tinh thần." if mental else
                     "Mình mới ghi nhận " + current + "." if current else "Bạn có thể kể một dấu hiệu đang làm bạn khó chịu.")
            reply += " Nếu bạn muốn mình giải thích một câu cụ thể, bạn có thể nhắc lại phần đó."
    elif move == "assessment_model":
        if high_temperature:
            return ("Mình ưu tiên việc đánh giá theo số đo bạn vừa báo.\n\n"
                    + _assessment_reply(conv, inference, "assessment", text))
        info = inference.get("diagnosis", {})
        if info.get("model_agreement"):
            name = info["model"]
            if name == "bernoulli_nb":
                name = "Bernoulli Naive Bayes"
            reply = (f"Lượt này dùng **{name}** đã huấn luyện sẵn trên DDXPlus. "
                     "Kết quả của mô hình trùng với nhóm đang được cơ sở tri thức xem xét.")
        else:
            reply = "Lượt này mình dùng cơ sở tri thức để xem các dấu hiệu bạn kể. Phiên chưa có kết quả đối chiếu từ DDXPlus."
        if re.search(r"\buci\b", fold_text(text)):
            reply = "Hai bộ UCI dùng cho phần thực nghiệm riêng của dự án. " + reply
    elif move == "assessment_learning":
        reply = ("Mình lưu dữ kiện bạn đã kể trong phiên và dùng dữ kiện mới để cập nhật phần đối chiếu. "
                 "Tham số mô hình được học trong một lần huấn luyện riêng trước khi chạy web.")
    elif move == "assessment_certainty":
        reply = "Điểm đánh giá trong bảng được tính trên nhiều bản ghi của bộ dữ liệu."
        if inference["results"]:
            name = inference["results"][0]["name_vi"]
            reply += f" Với dữ kiện bạn đã kể, **{name}** là nhóm có thể xem xét thêm."
        else:
            reply += " Dữ kiện của phiên này còn thiếu để nêu nhóm phù hợp."
    elif move == "acknowledgement":
        if pending:
            reply = "Ừ, mình đang nghe. Khi sẵn sàng, bạn có thể trả lời câu mình vừa hỏi hoặc kể thêm điều khác."
        elif mental:
            reply = "Mình đang nghe. Bạn cứ kể tiếp chuyện đang làm bạn bận tâm theo cách thấy thoải mái."
        elif current:
            reply = "Mình vẫn ghi nhận " + current + ". Bạn cứ kể thêm nếu có thay đổi, hoặc hỏi mình nên làm gì tiếp."
        else:
            reply = "Mình đây. Bạn có thể kể điều đang làm bạn khó chịu theo cách nói thường ngày."
    elif move == "ongoing":
        reply = ("Mình hiểu dấu hiệu vẫn còn. " + (f"Phiên đang theo dõi {current}." if len(signs) == 1 else
                 "Bạn đang nói đến dấu hiệu nào?"))
    elif move in {"progress", "unchanged"}:
        if mental and current:
            reply = f"Bạn đang nói đến cảm xúc hay dấu hiệu thể chất như {current}?"
        elif mental:
            reply = "Mình ghi nhận diễn biến bạn vừa kể. Điều gì về sức khỏe tinh thần đang ảnh hưởng đến bạn nhiều nhất lúc này?"
        elif move == "unchanged" and current:
            record_progress(conv, text)
            reply = "Mình ghi nhận tình trạng vẫn như trước. Những dấu hiệu đang theo dõi gồm " + current + "."
        else:
            direction = "nặng hơn" if re.search(r"\b(?:nang|te hon|kho chiu hon)\b", fold_text(text)) else "đỡ hơn"
            if move == "unchanged":
                reply = "Mình hiểu tình trạng vẫn vậy. Bạn đang nói đến dấu hiệu nào?"
            elif recorded := record_progress(conv, text):
                code, wording = recorded
                reply = f"Mình ghi nhận {symptoms_to_vietnamese([code])[0].lower()} {wording}."
            elif signs:
                reply = "Dấu hiệu nào trong số " + current + f" {direction}, hay bạn đang nói về cảm giác chung?"
            else:
                reply = f"Mình nghe bạn nói tình trạng {direction}. Bạn đang nói đến dấu hiệu nào?"
    elif understood.get("unknown"):
        label = ", ".join(symptoms_to_vietnamese(understood["unknown"])).lower()
        reply = f"Mình ghi nhận bạn chưa rõ về {label}. Bạn có thể kể điều mình thấy rõ nhất trước."
    elif mental:
        reply = "Bạn cứ nói theo cách của mình. Bạn có thể bắt đầu bằng một việc gần đây khiến mình thấy khó chịu hoặc lo lắng."
    elif pending.get("symptom"):
        label = symptoms_to_vietnamese([pending["symptom"]])[0].lower()
        reply = f"Về {label}, bạn có thể trả lời có, không hoặc chưa rõ. Bạn cũng có thể kể dấu hiệu khác đang làm bạn khó chịu."
    elif current:
        reply = "Bạn cứ kể từng chút. Trong các dấu hiệu đang có như " + current + ", điều nào làm bạn khó chịu nhất?"
    elif conv.get("last_dialogue_move") == "vague":
        reply = "Bạn có thể bắt đầu từ vị trí khó chịu, chẳng hạn ở họng, bụng hoặc đầu, rồi kể cảm giác ở đó."
    else:
        reply = "Khó tả cũng được. Bạn thử nói điều đang làm bạn khó chịu nhất, như một cảm giác hoặc một thay đổi gần đây."
    if inference.get("priority"):
        reply += "\n\nKhuyến nghị đi khám trong ngày vẫn áp dụng cho các dấu hiệu đã ghi nhận."
    return reply


def understand_automatic(text, conv, base=None, *, groq_consent=False, claim_cloud=None):
    """Explicit dictionary assertions win. LR may resolve contextual ambiguity.

    MLP is an experiment, not a production vote. An unavailable model never blocks
    chat. A configured LLM can suggest quoted mentions for the user to confirm.
    """
    if base is None:
        base = extract_symptoms_with_context(text)
    if base.get("needs_subject_confirmation"):
        return base
    result=copy.deepcopy(base)
    intent = chat_intent(text)
    if not base.get("mentions") and (intent != "symptoms" or not base.get("unparsed_complaint") or len(text.split()) < 3):
        return result
    labels={code:state for state,field in FIELDS.items() for code in base.get(field,[])}
    from assertion_model import analyse
    learned = analyse(text, "ml", extraction=base) if base.get("mentions") else {"status": "not_needed"}
    if learned["status"]=="ready":
        for item in learned["extraction"].get("mentions",[]):
            state, code, context = item["state"], item["code"], item["context"]
            if code == DIFFICULTY_SWALLOWING:
                continue
            context=re.sub(r"\b(?:o chua|chua mieng)\b","",context)
            context = UNFINISHED_RECOVERY.sub("", context)
            cue={"absent":r"\b(khong|chang|chua|no|not)\b", "resolved":r"\b(het|khoi|khong con)\b", "unknown":r"\b(chua ro|khong ro|khong chac|co le|hinh nhu)\b"}.get(state)
            cause_question=re.search(r"\b(?:khong ro|khong biet)\s+(?:tai sao|vi sao|nguyen nhan|sao)\b",context)
            if labels.get(code)=="present" and not cause_question and cue and re.search(cue,context):
                labels[code]=state
    from providers import chat_configuration, parse_message
    # A mixed sentence can contain a familiar symptom AND a paraphrase. Parse new
    # complaints too, while keeping explicit deterministic states authoritative.
    language_ms = 0
    local = {"status": "not_needed"}
    if intent == "symptoms" and base.get("unparsed_complaint"):
        from symptom_ranking import candidate_annotation, clarification_candidate
        started = monotonic()
        report = factual_text(text)
        candidates = symptom_language_candidates(report, labels)
        order = chat_configuration()["order"]
        legacy_cloud = order[0] in {"gemini", "openai"}
        if len(candidates) == 1 and not legacy_cloud:
            code = next(iter(candidates))
            if code not in conv["facts"]:
                result["language_suggestions"] = [code]
                result["language_candidates"] = [candidate_annotation(text, code, "dictionary", candidates[code])]
                local = {"status": "not_needed", "provider": "dictionary", "reason": "local_clarification"}
        elif not legacy_cloud:
            candidate = clarification_candidate(report, labels.keys() | conv["facts"].keys())
            if candidate:
                result["language_suggestions"] = [candidate["code"]]
                result["language_candidates"] = [candidate if report == text else
                    candidate_annotation(text, candidate["code"], "char_tfidf", score=candidate["confidence"])]
                local = {"status": "not_needed", "provider": "char_tfidf", "reason": "local_clarification"}
            elif order[0] == "lmstudio" and candidates:
                local = parse_message(report, conv.get("messages", []), conv.get("pending_question"), known=labels)
            elif order[0] == "groq" and groq_consent and report == text:
                local = parse_message(report, (), None, known=labels.keys() | conv["facts"].keys(),
                                      groq_consent=True, claim_cloud=claim_cloud)
        elif report == text:
            local = parse_message(report, (), None, known=labels, claim_cloud=claim_cloud)
        language_ms = round((monotonic() - started) * 1000)
    if local["status"]=="ready":
        for item in local["suggestions"]:
            code = item["code"]
            previous_state = conv["facts"].get(code, {}).get("state")
            if code not in labels and item["state"] != previous_state:
                result.setdefault("language_suggestions", []).append(code)
                result.setdefault("language_candidates", []).append(
                    candidate_annotation(text, code, local["provider"], item.get("evidence")))
    for state,field in FIELDS.items():
        result[field]=[code for code,value in labels.items() if value==state]
    result["intensities"]={code:base["intensities"].get(code,1.0) for code in result["confirmed"]}
    result["analysis"]={"ml":learned["status"],"language_model":local["status"],
                        "provider":local.get("provider","dictionary"),"reason":local.get("reason"),
                        "attempts":local.get("attempts",[]), "language_ms":language_ms}
    return result


def reconcile_semantic_slots(text, conv, understood, proposal):
    """Retain only literal, locally typed details anchored to one self mention."""
    mentions = [item for item in understood.get("mentions", ()) if item["state"] == "present" and item.get("clause_span")]
    for slot in proposal["slots"]:
        code, field, value, evidence = (slot[key] for key in ("code", "field", "value", "evidence"))
        if value not in evidence or text.count(evidence) != 1:
            continue
        start = text.index(evidence)
        end = start + len(evidence)
        # The excerpt alone can omit a nearby denial of the proposed detail.
        before = re.split(r"[,;.!?]", fold_assertions(text[:start]))[-1]
        if re.search(r"\b(?:khong|chua|chang)(?: (?:phai|co|ro|chac))?\s*$", before) or re.search(
                r"\b(?:khong|chua|chang)\b", fold_assertions(evidence)):
            continue
        targets = {item["code"] for item in mentions if item["clause_span"][0] <= start < end <= item["clause_span"][1]}
        if targets != {code} or field not in {"onset", "episode_duration", "frequency", "location"}:
            continue
        if field == "onset":
            checked = (duration_answer(value) or (None,))[0]
            key = "duration"
        elif field == "episode_duration":
            checked, key = (episode_length(value, answer=True) or (None,))[0], field
        elif field == "frequency":
            checked, key = (stated_frequency(value, standalone=True) or (None,))[0], field
        else:
            location = headache_location(value, standalone=True) if code == "headache" else None
            checked, key = (location or (None,))[0], field
        if checked and key not in conv["facts"].get(code, {}):
            understood.setdefault("fact_slot_values", {}).setdefault(code, {}).setdefault(key, (checked, evidence))


def shared_onset(conv, text):
    """Chỉ giải tham chiếu số nhiều khi đủ số dấu hiệu ở ngay lượt trước."""
    match = re.fullmatch(r"(?:ca hai|hai (?:cai|dau hieu|trieu chung) (?:do|nay)) "
                         r"(?:(?:deu|moi|bi|bat dau) )*(tu .+)", dialogue_phrase(text))
    if not match or not (stamp := detail_duration(text)):
        return None
    recent = [code for code in visible_symptom_codes(conv["confirmed_symptoms"])
              if conv["facts"][code]["turn"] == conv["turn_count"] - 1]
    if len(recent) != 2 or any(conv["facts"][k].get("duration") for k in recent):
        return [], stamp
    return recent, stamp


def update_profile(conv, text, understood=None):
    profile=conv.setdefault("profile",{})
    previous=dict(profile)
    understood = understood or extract_symptoms_with_context(text)
    original = text
    text = factual_text(text)
    folded=fold_text(text)
    if (temperature := measured_temperature(text)) is not None:
        profile["temperature_c"] = temperature
    pending = conv.get("pending_question") or {}
    if understood.get("confirmed") and UNKNOWN_ONSET.search(fold_assertions(text)):
        # Người dùng vừa cho biết không nhớ mốc, tránh hỏi lại ngay.
        if "field:duration" not in conv["asked_questions"]:
            conv["asked_questions"].append("field:duration")
        if "abdominal_pain" in understood["confirmed"] and "field:abdominal_duration" not in conv["asked_questions"]:
            conv["asked_questions"].append("field:abdominal_duration")
        if (pending.get("field") in {"duration", "abdominal_duration"}
                and onset_target(conv, pending) in (None, *understood["confirmed"])):
            conv["pending_question"] = None
    if temperature is not None and pending.get("field") == "temperature_c":
        conv["pending_question"] = None
    if age := understood.get("age_update"):
        if "age" in age:
            profile.pop("age_group", None)
            profile.pop("age_range", None)
        elif "age_group" in age:
            if age_scope(profile) != age["age_group"] or "age_range" in age:
                profile.pop("age", None)
                profile.pop("age_range", None)
        if age.get("age_unavailable") in {"unsure", "declined"}:
            for key in ("age", "age_range", "age_group"):
                profile.pop(key, None)
        if "age_unavailable" not in age:
            profile.pop("age_unavailable", None)
        profile.update(age)
        if pending.get("field") == "age":
            conv["pending_question"] = None
    pending = conv.get("pending_question") or {}
    for mention in understood.get("mentions", ()):
        if mention["state"] == "resolved" and mention.get("clause_span"):
            clause = original[slice(*mention["clause_span"])]
            cue = re.search(r"\b(?:hết|het|khỏi|khoi|dứt|dut)\b", clause, re.I)
            if cue and (stamp := detail_duration(clause[cue.end():])):
                mention["ended_at"] = stamp
    mentions = [m for m in understood.get("mentions", ()) if m["state"] == "present" and m.get("clause_span")]
    scoped = {m["code"]: original[slice(*m["clause_span"])] for m in mentions}
    times = {}
    slots = understood.setdefault("fact_slot_values", {})
    head_slots = understood.get("head_slot_answer", {})
    if "headache" in scoped:
        head_clause = before_unverified_cause(scoped["headache"])
        head_slots = {}
        if location := headache_location(head_clause):
            head_slots["location"] = location
        if length := episode_length(head_clause):
            head_slots["episode_duration"] = length
        head_span = next(m["clause_span"] for m in reversed(mentions) if m["code"] == "headache")
        if {m["code"] for m in mentions if m["clause_span"] == head_span} == {"headache"}:
            end = head_span[1]
            tail = original[end:].lstrip(" ,;")
            for part in re.split(r"[,;.!?]", tail, maxsplit=2)[:2]:
                if re.match(r"^\s*moi (?:lan|con)\b", fold_text(part)) and (length := episode_length(part, answer=True)):
                    head_slots["episode_duration"] = length
                elif frequency := stated_frequency(part, standalone=True):
                    head_slots["frequency"] = frequency
                else:
                    break
    if head_slots:
        slots["headache"] = head_slots
    for mention in mentions:
        code = mention["code"]
        shared = {m.get("implied_by", m["code"]) for m in mentions if m["clause_span"] == mention["clause_span"]}
        # Mỗi cụm có mốc riêng sau tên dấu hiệu, kể cả khi nối bằng “với”.
        if len(shared) > 1:
            nearby = sorted((m for m in mentions if m["clause_span"] == mention["clause_span"]),
                            key=lambda m: m["span"][0])
            tails = [original[m["span"][1]:nearby[i+1]["span"][0] if i+1 < len(nearby) else m["clause_span"][1]]
                     for i, m in enumerate(nearby)]
            if all(detail_duration(t) for t in tails) and not any(m.get("trend") for m in nearby):
                tail = tails[nearby.index(mention)]
                times[code] = mention["duration"] = stamp = detail_duration(tail)
                mention["time_kind"] = duration_kind(stamp)
                slots.setdefault(code, {})["duration"] = (stamp, stamp)
        if len(shared) == 1:
            clause = before_unverified_cause(scoped[code])
            duration = detail_duration(clause)
            if mention.get("trend"):
                if duration and re.search(r"\btu\b", fold_text(clause)):
                    slots.setdefault(code, {})["trend_time"] = (duration, clause.strip())
                duration = None
            episode = head_slots.get("episode_duration") if code == "headache" else None
            if duration and episode and fold_text(duration) == fold_text(episode[0]):
                duration = detail_duration(re.sub(re.escape(episode[1]), "", clause, count=1, flags=re.I))
            lead = activity_frame(clause)
            if not lead and duration and clause.casefold().startswith(duration.casefold() + " "):
                lead = activity_frame(clause[len(duration):])
            if lead:
                mention["circumstance"] = lead[0]
            elif code == "dizziness" and (waking := WAKE_FRAME.search(clause)):
                duration = duration or waking[1]
                mention["circumstance"] = waking[2]
            elif not mention.get("circumstance") and (span := mention.get("span")):
                tail = before_unverified_cause(original[span[1]:mention["clause_span"][1]]).strip(" .!?…")
                context = re.search(r"\b" + CIRCUMSTANCE + r"$", tail, re.I)
                if context and not detail_duration(context[0]) and not UNKNOWN_ONSET.search(fold_assertions(clause)):
                    mention["circumstance"] = context[0]
            if duration:
                times[code] = mention["duration"] = duration
                mention["time_kind"] = duration_kind(duration)
                slots.setdefault(code, {})["duration"] = (duration, duration if duration in clause else clause.strip())
            if frequency := stated_frequency(clause):
                mention["frequency"] = frequency[0]
                slots.setdefault(code, {})["frequency"] = frequency
            if circumstance := mention.get("circumstance"):
                if circumstance in clause:
                    slots.setdefault(code, {})["circumstance"] = (circumstance, circumstance)
        if code == "cough" and re.search(r"\bho khan\b", mention.get("match_text", "")):
            mention["quality"] = "ho khan"
        elif code == "cough" and re.search(r"\b(?:co )?(?:dom|dam)\b", mention.get("match_text", "")):
            mention["quality"] = "ho có đờm"
    # Giữ ô thời gian cũ cho câu đáp riêng hoặc khi chỉ có một mốc rõ trong lượt.
    if len(mentions) == 2 and all(m.get("span") for m in mentions) and len({tuple(m["clause_span"]) for m in mentions}) == 1:
        left, right = sorted(mentions, key=lambda m: m["span"][0])
        join = fold_text(original[left["span"][1]:right["span"][0]]).strip()
        tail = original[right["span"][1]:right["clause_span"][1]]
        if (join in {"voi", "va"} and not any(m.get("trend") for m in mentions)
                and (stamp := detail_duration(tail)) and not detail_duration(original[:left["span"][0]])):
            for m in mentions:
                code = m["code"]
                times[code] = m["duration"] = stamp
                m["time_kind"] = duration_kind(stamp)
                slots.setdefault(code, {})["duration"] = (stamp, tail.strip())
    onset = understood.get("onset_answer")
    if times:
        duration = next(iter(times.values())) if len(set(times.values())) == 1 else None
    elif onset:
        duration = onset[0]
    elif not understood.get("mentions") and pending.get("field") in {"duration", "abdominal_duration"}:
        if onset_target(conv, pending) and (onset := duration_answer(text)):
            understood["onset_answer"] = onset
        duration = onset[0] if onset else None
    elif ((not pending or pending.get("field") in {"duration", "abdominal_duration"}) and not understood.get("block_relative_slots")
          and (not understood.get("mentions") or re.fullmatch(r"\s*(?:từ|tu|khoảng|khoang)\b[^.!?]+[.!]?", text, re.I))):
        duration = detail_duration(before_unverified_cause(text))
    else:
        duration = None
    correction = understood.get("onset_correction")
    if duration and ((correction and correction[0] != "abdominal_pain") or (
            not correction and pending.get("field") not in {"abdominal_duration", "headache_episode"})):
        profile["duration"] = duration
    bowel = understood.get("bowel_update", {})
    profile.update({key: bowel[key] for key in ("bowel_form", "bowel_frequency") if key in bowel})
    if "diarrhea" in understood.get("confirmed", ()):
        profile.pop("bowel_form", None)
    if re.search(r"\b(?:toi|tui|minh|em) la nam\b|^nam(?:[, ]+\d+\s+tuoi)?$", folded.strip(" .,!?")):
        profile["sex"] = "male"
    elif re.search(r"\b(?:toi|tui|minh|em) la nu\b|^nu(?:[, ]+\d+\s+tuoi)?$", folded.strip(" .,!?")):
        profile["sex"] = "female"
    pregnancy = re.search(r"\b(?:toi|tui|minh|em) (?:dang )?(?:(khong|chua) )?(?:mang thai|co thai)\b", folded)
    if pregnancy:
        profile["pregnant"] = pregnancy[1] is None
    impact = IMPACT_STATEMENT.search(dialogue_phrase(text))
    if (impact and (pending.get("field") == "impact" or conv["confirmed_symptoms"] or mentions)
            or re.search(r"\b(?:anh huong.*\b(?:ngu|nghi ngoi|sinh hoat|lam viec|an uong)|(?:kho|mat) ngu|"
                         r"khong (?:the )?ngu|ngu khong (?:yen|duoc)|khong lam viec duoc)\b", folded)):
        stated = impact[0] if impact else folded
        if re.search(r"(?:khong|hong|chang) (?:bi )?anh huong (?:nhieu|lam|dang ke|may)|anh huong (?:it|nhe)", stated):
            profile["impact"] = "nhẹ"
        elif re.search(r"(?:khong|hong|chang) (?:bi )?anh huong", stated):
            profile["impact"] = "không ảnh hưởng"
        else:
            profile["impact"] = ("nhiều" if re.search(r"\b(?:rat|nhieu|khong (?:the )?(?:ngu|lam viec))\b", stated)
                                 else "nhẹ" if re.search(r"\bnhe\b", stated) else "có ảnh hưởng")
        profile["impact_area"]="nghỉ ngơi/giấc ngủ" if re.search(r"\b(?:ngu|nghi ngoi)\b",folded) else "sinh hoạt"
        if not duration and not understood.get("block_relative_slots") and not mentions:
            if impact_duration := detail_duration(before_unverified_cause(text)):
                profile["impact_duration"] = impact_duration
                profile.setdefault("duration", impact_duration)
        if pending.get("field") == "impact":
            conv["pending_question"] = None
    current = set(understood.get("confirmed", ()))
    past = {m["code"] for m in understood.get("mentions", ()) if m["temporal"] == "past" and m["state"] == "unknown"}
    ended = {code for key in ("denied", "resolved", "unknown") for code in understood.get(key, ())} - past
    if "restlessness" in ended and profile.get("impact_area") == "nghỉ ngơi/giấc ngủ":
        for field in ("impact", "impact_area", "impact_duration"):
            profile.pop(field, None)
    if "headache" in ended:
        for field in ("headache_side", "headache_laterality", "headache_quality", "headache_severity", "headache_episode", "sensory_sensitivity"):
            profile.pop(field, None)
    if "abdominal_pain" in ended:
        profile.pop("abdominal_location", None)
        profile.pop("abdominal_duration", None)
    head_context = ("headache" in current or
                    (not current and not understood.get("block_relative_slots") and
                     ("headache" in conv["confirmed_symptoms"] or pending.get("field", "").startswith("headache_"))))
    competing_location = {"abdominal_pain", "chest_pain", "back_pain", "neck_pain"} & scoped.keys()
    head_text = fold_text(scoped["headache"]) if "headache" in scoped and competing_location else folded
    def explicit(pattern):
        matches=list(re.finditer(pattern,head_text))
        if not matches:
            return None
        prefix=head_text[max(0,matches[-1].start()-24):matches[-1].start()]
        return not bool(re.search(r"\b(?:khong|chang|chua)(?:\s+(?:bi|co|dau|thay|he)){0,2}\s*$",prefix))
    if head_context and "headache" not in ended:
        location = head_slots.get("location")
        # Một câu bổ sung có thể nhắc vị trí dù NLP không có lại từ “đau đầu”.
        if not location and not current and not conv.get("pending_paused") and not understood.get("block_relative_slots"):
            if re.search(r"^(?:nhuc|dau) (?:o )?(?:ben|nua) ", head_text):
                location = headache_location(text)
        if location:
            slots.setdefault("headache", {})["location"] = location
            side, laterality = headache_sides(location[0])
            if side:
                profile["headache_side"] = side
            elif re.search(r"\b(?:noi nham|dinh chinh)\b", folded):
                profile.pop("headache_side", None)
            if laterality:
                profile["headache_laterality"] = laterality
            else:
                profile.pop("headache_laterality", None)
        pulsing=explicit(r"theo nhip|dap theo|dau giat|giat theo")
        if pulsing:
            profile["headache_quality"]="theo nhịp mạch"
        elif pulsing is False:
            profile["headache_quality"]="không theo nhịp mạch"
        elif "nhoi" in head_text:
            profile["headache_quality"]="nhói"
        if "nhe" in head_text:
            profile["headache_severity"]="nhẹ"
        if episode := head_slots.get("episode_duration"):
            profile["headache_episode"] = fold_text(episode[0])
        sensitivity=explicit(r"(?:so|ngai|nhay(?: cam)?|choi) (?:voi )?(?:anh sang|am thanh|tieng dong)")
        if sensitivity is not None:
            profile["sensory_sensitivity"]=sensitivity
    abdominal_context="abdominal_pain" in current or pending.get("field","").startswith("abdominal_")
    if abdominal_context and "abdominal_pain" not in ended:
        abdominal_clause = scoped.get("abdominal_pain", text)
        if ("abdominal_pain" in current or not understood.get("block_relative_slots")) and (location := abdominal_location(abdominal_clause)):
            profile["abdominal_location"] = location[0]
            slots.setdefault("abdominal_pain", {})["location"] = location
        abdominal_time = times.get("abdominal_pain")
        if not mentions and not current - {"abdominal_pain"} and pending.get("field") == "abdominal_duration":
            abdominal_time = duration
        if abdominal_time:
            profile["abdominal_duration"] = abdominal_time
    for field in ("headache_side","headache_episode","abdominal_location","abdominal_duration","duration"):
        detail_received = ((field == "headache_side" and "location" in head_slots)
                           or (field == "headache_episode" and "episode_duration" in head_slots)
                           or (field in {"duration", "abdominal_duration"} and bool(
                               onset or onset_target(conv, pending) in times
                               or (field == "duration" and not pending.get("target_symptom") and times))))
        if pending.get("field") == field and (detail_received or (field == "abdominal_location" and profile.get(field))
                                              or re.fullmatch(r"(?:toi )?(?:khong biet|chua ro|khong ro)", folded)):
            conv["pending_question"]=None
    conv["profile_updates"]={key:value for key,value in profile.items() if previous.get(key)!=value}
    if temperature is not None:
        conv["profile_updates"]["temperature_c"] = temperature
    return profile


def complaint_path(conv):
    present=set(conv["confirmed_symptoms"])
    if "chest_pain" in present:
        return None
    paths = {"abdominal": present & {"abdominal_pain"}, "head": present & {"headache", "dizziness", "spinning_movements"}}
    recent = {path: max(conv["facts"][code]["turn"] for code in codes) for path, codes in paths.items() if codes}
    return assessment_paths()[max(recent, key=recent.get)] if recent else None


def question_for_partial_match(conv, asked):
    present = set(conv["confirmed_symptoms"])
    unavailable = set(conv["facts"]) | asked
    choices = []
    for rule in guidance_data()["assessment_rules"]:
        required = set(rule["required"])
        covered = required & present
        if (rule.get("priority") or not covered or present.intersection(rule.get("exclude", ()))
                or (rule.get("profile_any") and not _profile_matches(conv["profile"], rule["profile_any"]))):
            continue
        missing = required - present
        alternatives = set(rule.get("any", ()))
        if (len(missing) > 1 or missing & unavailable
                or (alternatives and not present & alternatives and alternatives <= unavailable)):
            continue
        candidates = missing or (alternatives - unavailable if not present & alternatives else set())
        for code in candidates:
            choices.append((-len(covered), len(missing), code))
    if not choices:
        return None
    _, _, code = min(choices)
    label = symptoms_to_vietnamese([code])[0].lower()
    return {"kind": "differential", "symptom": code, "text": f"Bạn có {label} không?",
            "reason": "Thông tin này giúp đối chiếu các dấu hiệu đang có."}


def next_question(conv, inference, language_suggestions=(), *, requested_assessment=False):
    """Ask one missing detail once; free text remains the normal input."""
    profile=conv.get("profile",{})
    asked = conv["asked_questions"]
    known_questions = {key.removeprefix("field:symptom:") for key in asked}
    pending = conv.get("pending_question") or {}
    active = visible_symptom_codes(conv["confirmed_symptoms"])
    onsets_known = bool(active) and all(conv["facts"].get(code, {}).get("duration") for code in active)
    if onsets_known and pending.get("field") == "duration":
        pending = {}
        conv["pending_question"] = None
    age_missing = age_scope(profile) == "unknown" and not profile.get("age_unavailable")
    if inference.get("priority"):
        conv["pending_question"] = None
        return None
    if requested_assessment and not inference["results"] and temperature_needed(conv):
        question = {"kind": "clarification", "field": "temperature_c", "text":
                    "Bạn đã đo nhiệt độ chưa? Nếu vừa đo, số đo là bao nhiêu độ?"}
        conv["pending_question"] = question
        asked.append("field:temperature_c")
        return question
    if requested_assessment and inference.get("needs_age") and profile.get("age_unavailable"):
        return None
    if pending.get("field") == "age":
        if age_missing and conv["confirmed_symptoms"]:
            return None
        conv["pending_question"] = None
    # The age question validates eligibility for an explicitly requested assessment.
    # It can be asked once even after the symptom interview budget is exhausted.
    mature = len(conv["confirmed_symptoms"]) >= 3 and not inference.get("interview_question")
    if (age_missing and inference.get("needs_age") and "field:age" not in asked
            and (requested_assessment or (mature and len(asked) < 3 and not pending))):
        question = {"kind": "clarification", "field": "age", "group_confirmation": True, "text":
                    "Nếu muốn đối chiếu theo bệnh, bạn có thể cho biết mình đã đủ 18 tuổi chưa?",
                    "reason": "Phần đối chiếu hiện dùng dữ liệu người trưởng thành."}
        conv["pending_question"] = question
        asked.append("field:age")
        return question
    if len(asked) >= 3:
        return None
    if interview := inference.get("interview_question"):
        if interview["symptom"] in asked:
            return None
        asked.append(interview["symptom"])
        conv["pending_question"] = {**interview, "kind": "clarification"}
        return conv["pending_question"]
    code, report = current_report(conv)
    unresolved = [name for name, item in conv.get("reported_conditions", {}).items()
                  if item["state"] in {"reported", "suspected"}]
    if len(unresolved) > 1 and "condition:multiple" not in asked:
        asked.append("condition:multiple")
        question = {"kind": "clarification", "text": "Bạn đã có kết quả xét nghiệm hoặc chẩn đoán cụ thể nào chưa?"}
        conv["pending_question"] = question
        return question
    if len(unresolved) == 1 and report and report["state"] in {"reported", "suspected"} and "condition:" + code not in asked:
        name = reported_definitions()[code]["name"]
        question = {"kind": "clarification", "condition": code,
                    "text": f"Bạn đã xét nghiệm hoặc được bác sĩ xác nhận {name}, hay đang tự nghi ngờ?"}
        asked.append("condition:" + code)
        conv["pending_question"] = question
        return question
    if report and not inference.get("rule"):
        conv["pending_question"] = None
        return None
    if rule := inference.get("rule"):
        question = rule.get("question")
        conv["pending_question"] = None
        if question and question["symptom"] not in conv["facts"] and question["symptom"] not in known_questions:
            asked.append(question["symptom"])
            conv["pending_question"] = {**question, "kind": "clarification"}
        return conv["pending_question"]
    for code in language_suggestions:
        if code in known_questions or code in conv["facts"]:
            continue
        label = symptoms_to_vietnamese([code])[0].lower()
        question = {"kind": "clarification", "symptom": code,
                    "text": f"Mình muốn hiểu đúng ý bạn. Hiện bạn có {label} không?"}
        conv["asked_questions"].append(code)
        conv["pending_question"] = question
        return question
    if not conv["confirmed_symptoms"]:
        conv["pending_question"] = None
        return None
    path=complaint_path(conv)
    if age_scope(profile) == "minor" and not path:
        conv["pending_question"] = None
        return None
    choices=path["questions"] if path and (not inference["results"] or "abdominal_pain" in conv["confirmed_symptoms"]) else []
    if "headache" not in conv["confirmed_symptoms"]:
        choices = [question for question in choices if not question["field"].startswith("headache_")]
    if not choices:
        # Mẫu đã đủ dấu hiệu, chỉ còn chờ điều kiện tuổi. Tránh rẽ sang
        # mẫu yếu hơn chỉ vì hai mẫu cùng chứa một dấu hiệu.
        differential = None if inference.get("needs_age") else question_for_partial_match(conv, known_questions)
        if differential:
            asked.append(differential["symptom"])
            conv["pending_question"] = differential
            return differential
        choices=[{"field":"duration","text":"Những biểu hiện này bắt đầu từ khi nào?"}]
        if not inference["results"]:
            choices+=[{"field":"impact","text":"Tình trạng này ảnh hưởng đến ngủ, ăn uống hoặc làm việc của bạn như thế nào?"},
                      {"field":"associated_symptoms","text":"Ngoài điều đã kể, bạn còn khó chịu nào khác không?"}]
    expanded=[]
    for question in choices:
        if question["field"]=="digestive_associated":
            expanded.extend({"field":"symptom:"+code,"symptom":code,"text":question_text} for code,question_text in
                            [("vomiting","Bạn đã nôn chưa?"),("diarrhea","Bạn có đi ngoài phân lỏng hoặc tiêu chảy không?"),("fever","Bạn có sốt không?")])
        else:
            expanded.append(question)
    choices=expanded
    asked=conv["asked_questions"]
    # Existing sessions may already contain the old generic duration question.
    if any("tu khi nao" in fold_text(m["content"]) for m in conv.get("messages",[]) if m["role"]=="bot"):
        if "field:duration" not in asked:
            asked.append("field:duration")
            known_questions.add("field:duration")
    for question in choices:
        field=question["field"]
        answered=bool(profile.get(field))
        if field=="duration":
            answered=answered or onsets_known
        elif field=="headache_side":
            answered=answered or bool(conv["facts"].get("headache", {}).get("location"))
        elif field.startswith("symptom:"):
            answered=question["symptom"] in conv["facts"]
        elif field=="associated_symptoms":
            answered=len(conv["facts"])>1
        key = question.get("symptom") or "field:" + field
        if not answered and key not in known_questions and len(asked) < 3:
            asked.append(key)
            conv["pending_question"]={**question,"kind":"clarification"}
            if field == "duration" and len(active) == 1:
                conv["pending_question"]["target_symptom"] = active[0]
            return conv["pending_question"]
    conv["pending_question"]=None
    return None


def remember(conv, user, reply):
    # Các khối khuyến nghị có thể dùng chung một trang nguồn.
    cited = set()
    kept = []
    for line in reply.splitlines():
        links = line.split(" · ")
        matches = [re.fullmatch(r"\[[^\]]+\]\((https?://[^\s()]+)\)", link) for link in links]
        if all(matches):
            distinct = []
            for link, match in zip(links, matches):
                if match[1] not in cited:
                    cited.add(match[1])
                    distinct.append(link)
            if distinct:
                kept.append(" · ".join(distinct))
        else:
            kept.append(line)
    reply = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    messages=conv.setdefault("messages",[])
    messages.extend([{"role":"user","content":user},{"role":"bot","content":reply[:7000]}])
    conv["messages"]=messages[-60:]
    return reply


def information_reply(text):
    phrase = fold_text(text)
    if SWALLOWING_DIFFICULTY.search(phrase):
        return ("**Khó nuốt (nuốt vướng):** là cảm giác thức ăn, nước uống hoặc nước bọt bị vướng, nghẹn hoặc khó trôi khi nuốt; "
                "cần phân biệt với cảm giác đau rát họng khi nuốt. Nếu đang gặp khó nuốt, bạn nên liên hệ cơ sở y tế sớm để được đánh giá. "
                "nếu không nuốt được hoặc kèm khó thở, hãy tìm trợ giúp khẩn cấp.\n\n"
                "[Nguồn NHS](https://www.nhs.uk/symptoms/swallowing-problems-dysphagia/)")
    if re.search(r"\bkho tho\b", phrase):
        return ("Khó thở có nhiều nguyên nhân. Nếu ai đó đang khó thở đến mức không nói thành lời "
                "hoặc thấy ngực nặng, tức, hãy liên hệ cấp cứu ngay. Bạn đang hỏi để tìm hiểu hay "
                "dấu hiệu này đang xảy ra?\n\n[Nguồn NHS](https://www.nhs.uk/symptoms/shortness-of-breath/)")
    if re.search(r"\b(?:tu tu|tu sat|tu lam (?:hai|dau))\b", phrase):
        return ("Nếu ai đó có thể làm hại bản thân ngay lúc này, hãy giúp họ liên hệ cấp cứu hoặc đến khoa cấp cứu. "
                "Bạn đang hỏi để tìm hiểu hay đang lo cho một người cụ thể?\n\n"
                "[Nguồn NHS](https://www.nhs.uk/nhs-services/mental-health-services/where-to-get-urgent-help-for-mental-health/)")
    if re.search(r"\bhoi (?:ve )?suc khoe\b", phrase):
        return "Bạn muốn tìm hiểu điều gì về sức khỏe? Bạn có thể nói tên chủ đề hoặc hỏi theo cách thường ngày."
    topics=mentioned_topics(text)[:2]
    if not topics:
        return "Phần tài liệu ngoại tuyến của mình chưa có mục đủ rõ cho câu hỏi này. Bạn có thể nói thêm phần bạn muốn tìm hiểu không?"
    replies = []
    for topic in topics:
        reply = f"**{topic['title']}:** {topic['description']}\n[Nguồn NHS]({topic['url']})"
        if url := medquad_reference(topic["id"]):
            reply += f" · [MedlinePlus]({url})"
        replies.append(reply)
    return "\n\n".join(replies)


def swallowing_pain_reply(conv):
    acknowledgement = "Mình vẫn ghi nhận đau họng khi nuốt."
    previous = next((m["content"] for m in reversed(conv["messages"]) if m["role"] == "bot"), "")
    if not conv["facts"]["sore_throat"].get("duration") and not previous.startswith(acknowledgement):
        return acknowledgement + " Nếu nhớ, bạn kể thêm cơn đau khi nuốt bắt đầu lúc nào và đang ảnh hưởng việc ăn uống ra sao."
    topic = next(topic for topic in guidance() if topic["id"] == "pharyngitis")
    return f"{acknowledgement} {topic['seek']}\n\n[Nguồn NHS]({topic['url']})"


def sourced_reply(conv, inference, rule, intent, text):
    primary, *others = inference["results"]
    topic = inference["topic"]
    context = tuple(row["disease"] for row in inference["results"])
    current_key = rule["id"] + ":" + inference["diagnosis"]["action"] + ":" + ",".join(context)
    same_assessment = conv.get("reply_context") == current_key
    conv["reply_context"] = current_key
    updates = conv.get("profile_updates", {})
    duration = updates.get("abdominal_duration") or updates.get("duration")
    lines = ["Mình ghi nhận thời gian bạn vừa nói là " + duration + "."] if duration else []
    step = rule.get("next_step") or (topic["care"] + " " + topic["seek"])
    if inference["priority"] and not rule.get("priority"):
        step = "Bạn nên đi khám trong ngày để kiểm tra các triệu chứng tiết niệu và những yếu tố bạn đã kể."
    if inference["priority"] or intent == "care":
        lines.append("**Bước tiếp theo**\n" + step)
    if same_assessment and intent == "symptoms":
        current = [code for code, fact in conv["facts"].items()
                   if fact["turn"] == conv["turn_count"] and fact["state"] == "present"]
        if current:
            lines.append("Mình đã ghi thêm " + ", ".join(symptoms_to_vietnamese(current)).lower() + ".")
        denied = [code for code, fact in conv["facts"].items()
                  if fact["turn"] == conv["turn_count"] and fact["state"] == "absent"]
        if denied:
            lines.append("Mình ghi nhận bạn nói không có " + ", ".join(symptoms_to_vietnamese(denied)).lower() + ".")
        if not inference["priority"]:
            lines.append("**Nhận định hiện tại** vẫn hướng đến " + primary["name_vi"].lower() + ".")
    else:
        assessment = rule.get("assessment")
        if not assessment:
            assessment = f"Các dấu hiệu này có thể phù hợp với **{primary['name_vi']}**. {topic['description']}"
        lines.append("**Khả năng cần xem xét**\n" + assessment)
        signs = [code for code in primary["supporting"] if code != "fever" or "high_fever" not in primary["supporting"]]
        lines.append("Dấu hiệu liên quan gồm " + ", ".join(symptoms_to_vietnamese(signs)).lower() + ".")
    for result in others:
        signs = ", ".join(symptoms_to_vietnamese(result["supporting"])).lower()
        heading = "Nhóm khác cũng cần khám trong ngày" if result["severity"] == "high" else "Nhóm dấu hiệu khác"
        lines.append(f"**{heading}**\n{signs.capitalize()} cũng gợi ý xem xét {result['name_vi'].lower()}.")
    covered = {code for result in inference["results"] for code in result["supporting"]}
    other = (set(conv["confirmed_symptoms"]) & {"cough", "diarrhea"}) - covered
    if primary["disease"] == "uti" and other:
        lines.append(", ".join(symptoms_to_vietnamese(sorted(other))).lower().capitalize() +
                     " cũng cần được báo khi khám vì có thể có nguyên nhân khác.")
    if not inference["priority"] and intent != "care" and not (same_assessment and intent == "symptoms"):
        lines.append("**Bước tiếp theo**\n" + step)
    if intent == "care" and re.search(r"\b(?:thuoc|khang sinh)\b", fold_text(text)):
        lines.append("Hãy trao đổi với bác sĩ hoặc dược sĩ trước khi chọn thuốc.")
    sources = {source["url"]: source["name"] for row in inference["results"] for source in row["sources"]}
    lines.append(" · ".join(f"[{name}]({url})" for url, name in sources.items()))
    return "\n\n".join(lines)


def compose_reply(conv, inference, intent, text, *, added_signs=()):
    if intent == "alternatives" and not inference.get("priority"):
        names = [r["name_vi"] for r in inference["results"]]
        if names:
            return ("Các khả năng có căn cứ hiện tại là " + ", ".join(names) +
                    ". Mình chưa đủ dữ kiện để nêu thêm khả năng khác hoặc loại trừ nguyên nhân khác.")
        return _assessment_reply(conv, inference, "assessment", text)
    if intent == "interview_help" and not inference.get("priority"):
        pending = conv.get("pending_question")
        if pending:
            return "Bạn có thể bổ sung chi tiết này nếu còn nhớ. " + pending["text"]
        return "Bạn có thể bổ sung thay đổi mới hoặc dấu hiệu đang làm bạn khó chịu nhất."
    if intent in ASSESSMENT_QUESTIONS:
        return dialogue_reply(conv, inference, intent, text, {})
    if intent == "context_reason":
        names = ", ".join(symptoms_to_vietnamese(conv["confirmed_symptoms"]))
        evidence = f"Mình đang ghi nhận {names}. " if names else ""
        reply = evidence + "Chưa đủ căn cứ để nói các dấu hiệu có cùng nguyên nhân hoặc xác nhận nguyên nhân bạn đang hỏi."
        if inference.get("priority"):
            reply += "\n\n" + _assessment_reply(conv, inference, "assessment", text)
        return reply
    if intent == "summary":
        lines = []
        for state, label in FACT_STATE_LABELS.items():
            signs = [code for code, fact in conv["facts"].items() if fact["state"] == state]
            if signs:
                lines.append(f"**{label}** — " + ", ".join(symptoms_to_vietnamese(signs)))
        lines.extend(symptom_times(conv))
        for field, label in (("bowel_form", "Tính chất phân"), ("bowel_frequency", "Tần suất đi ngoài")):
            if value := conv["profile"].get(field):
                lines.append(f"**{label}** — {value}")
        if (temperature := conv["profile"].get("temperature_c")) is not None:
            lines.append("**Nhiệt độ đã báo** — " + format_temperature(temperature))
        reports = reported_condition_views(conv, reported_definitions())
        if reports:
            lines.append("**Thông tin bệnh bạn báo** — " +
                         " · ".join(f"{item['name']} ({item['label']})" for item in reports))
        if inference.get("priority"):
            lines.append("Khuyến nghị đi khám trong ngày vẫn áp dụng cho các dấu hiệu đã ghi nhận.")
        if not lines:
            return "Phiên này chưa có dữ kiện để tóm tắt. Bạn có thể kể dấu hiệu đang làm mình khó chịu."
        return "**Tóm tắt dữ kiện trong phiên**\n\n" + "\n\n".join(lines)
    if intent in {"information", "about", "thanks"}:
        return _assessment_reply(conv, inference, intent, text)
    code, report = current_report(conv, include_changed=True)
    if not report or (report["turn"] != conv["turn_count"] and inference.get("rule") and
                      not any(re.search(rf"\b{re.escape(alias)}\b", fold_text(text))
                              for alias in reported_definitions()[code]["aliases"])):
        return _assessment_reply(conv, inference, intent, text, added_signs=added_signs)

    definition = reported_definitions()[code]
    topic = next(topic for topic in guidance() if topic["id"] == definition["topic"])
    name = definition["name"]
    state = report["state"]
    acknowledgement = {
        "reported": f"Mình ghi nhận bạn báo đang mắc {name}. Bạn chưa nêu kết quả xét nghiệm hoặc chẩn đoán xác nhận.",
        "suspected": f"Mình ghi nhận bạn đang nghi ngờ {name}.",
        "test_positive": f"Mình ghi nhận bạn báo xét nghiệm {name} dương tính.",
        "clinician_reported": f"Mình ghi nhận bạn báo đã được bác sĩ chẩn đoán {name}.",
        "test_negative": f"Mình ghi nhận bạn báo xét nghiệm {name} âm tính. Kết quả này cần được xem cùng triệu chứng và loại xét nghiệm.",
        "denied": f"Mình đã ghi nhận đính chính của bạn về {name}.",
        "past": f"Mình đã ghi {name} vào phần tiền sử bạn cung cấp.",
    }[state]
    also_suspected = [reported_definitions()[other]["name"] for other, item in conv.get("reported_conditions", {}).items()
                      if other != code and item["turn"] == report["turn"] and item["state"] == "suspected"]
    if also_suspected:
        acknowledgement += " Bạn cũng đang cân nhắc " + ", ".join(also_suspected) + "."
    if age_scope(conv["profile"]) != "adult":
        return _assessment_reply(conv, inference, intent, text) + "\n\n" + acknowledgement

    if inference.get("priority"):
        previous = conv.get("processing", {}).get("diagnosis", {})
        if intent == "symptoms" and previous.get("pattern") == inference["diagnosis"].get("pattern") and previous.get("action") == "same_day":
            return acknowledgement + "\n\nKhuyến nghị đi khám trong ngày vẫn áp dụng. Hãy báo cả thông tin bạn vừa bổ sung khi khám."
        return acknowledgement + "\n\n" + _assessment_reply(conv, inference, intent, text)

    parts = [acknowledgement]
    if state in ACTIVE_REPORTS:
        if topic.get("comparison_url"):
            parts.append(topic["description"] + f" [CDC]({topic['comparison_url']})")
        if not inference.get("rule"):
            parts.append("**Bước tiếp theo**\n" + topic["care"] + " " + topic["seek"])
            parts.append(f"[NHS]({topic['url']})")
    if inference.get("rule") or state not in ACTIVE_REPORTS or complaint_path(conv):
        parts.append(_assessment_reply(conv, inference, intent, text))
    return "\n\n".join(parts)


def symptom_details(conv):
    """Danh sách chi tiết dùng chung cho sidebar và tóm tắt."""
    groups = []
    profile = conv["profile"]
    for code, fact in visible_fact_items(conv):
        if fact["state"] not in {"present", "resolved"}:
            continue
        values = dict(fact)
        # Đọc phiên cũ mà không ghi lại SQLite hoặc suy ra vị trí chi tiết hơn.
        if fact["state"] == "present" and code == "headache":
            laterality = profile.get("headache_laterality")
            values.setdefault("location", f"bên {laterality}" if laterality else profile.get("headache_side"))
            values.setdefault("episode_duration", profile.get("headache_episode"))
        if fact["state"] == "present" and code == "abdominal_pain":
            values.setdefault("location", profile.get("abdominal_location"))
            values.setdefault("duration", profile.get("abdominal_duration"))
        values["trend"] = {"improving": "đỡ hơn", "worse": "nặng hơn", "unchanged": "không đổi"}.get(fact.get("trend"))
        values["severity"] = {"low": "nhẹ", "moderate": "vừa", "high": "rõ hoặc nặng"}.get(fact.get("severity"))
        keys = (
            ("location", "Vị trí"), ("duration", "Khởi phát" if fact.get("time_kind") == "onset" else "Thời gian"),
            ("episode_duration", "Thời lượng mỗi cơn"), ("elapsed_duration", "Thời gian kéo dài"), ("circumstance", "Bối cảnh"),
            ("frequency", "Tần suất"), ("quality", "Đặc điểm"), ("severity", "Mức độ"), ("trend", "Diễn biến"),
            ("ended_at", "Thời điểm hết"),
        )
        details = [{"field": key, "label": label, "value": values[key]} for key, label in keys if values.get(key)]
        if details:
            groups.append({"code": code, "label": symptoms_to_vietnamese([code])[0],
                           "state": fact["state"], "details": details})
    return groups


def symptom_times(conv):
    lines = []
    groups = {group["code"]: group for group in symptom_details(conv)}
    for code, fact in visible_fact_items(conv):
        sign = symptoms_to_vietnamese([code])[0].lower()
        for item in groups.get(code, {}).get("details", ()):
            state = " (đã hết)" if fact["state"] == "resolved" and item["field"] != "ended_at" else ""
            lines.append(f"{item['label']} {sign}{state} — {item['value']}")
        if fact.get("prior_episode") and fact.get("recurrence"):
            lines.append(f"Lần trước có {sign} — {fact['prior_episode']}. Xuất hiện lại — {fact['recurrence']}.")
    return lines


def impact_phrase(profile):
    level = profile["impact"]
    return ({"nhẹ": "ảnh hưởng nhẹ", "nhiều": "ảnh hưởng nhiều"}.get(level, level)
            + " đến " + profile.get("impact_area", "sinh hoạt"))


def _reported_fever_with_throat_pain(conv):
    return {"high_fever", "sore_throat"} <= set(conv["confirmed_symptoms"])


def temperature_needed(conv):
    return (_reported_fever_with_throat_pain(conv) and "temperature_c" not in conv["profile"]
            and "field:temperature_c" not in conv["asked_questions"])


def _assessment_reply(conv, inference, intent, text, *, added_signs=()):
    """Render a provisional impression and actions, never a medical probability."""
    if intent=="information":
        reply = information_reply(text)
        if inference.get("diagnosis", {}).get("pattern") == "high_measured_temperature":
            return reply + "\n\n" + _assessment_reply(conv, inference, "care", text)
        if inference.get("priority"):
            reply += "\n\nVề các dấu hiệu của phiên này, khuyến nghị đi khám trong ngày vẫn áp dụng."
        return reply
    if intent=="about":
        return "Mình là Y-AI. Bạn có thể kể tự nhiên tình trạng đang gặp, hỏi lại, hoặc sửa thông tin. Mình hỗ trợ nhận định sơ bộ và chuẩn bị trước khi khám, không xác nhận chẩn đoán hay kê đơn."
    if intent=="thanks":
        return "Không có gì. Bạn có thể kể thêm hoặc hỏi lại về tình trạng vừa trao đổi; mình vẫn giữ thông tin của phiên này."
    if inference.get("diagnosis", {}).get("pattern") == "high_measured_temperature":
        temperature = format_temperature(conv["profile"]["temperature_c"])
        return (f"**Nhiệt độ đã báo: {temperature}.** Nếu đây là số đo hiện tại, hãy liên hệ cơ sở y tế ngay để được đánh giá.\n\n"
                "[Nguồn MedlinePlus](https://medlineplus.gov/ency/article/003090.htm)")
    present = conv["confirmed_symptoms"]
    labels = []
    for code in visible_symptom_codes(present):
        fact = conv["facts"].get(code, {}) if intent == "assessment" else {}
        label = (fact.get("quality") or "").capitalize() or symptoms_to_vietnamese([code])[0]
        if fold_text(fact.get("frequency") or "") == "tung con":
            label += " từng cơn"
        labels.append(label)
    display = ", ".join(labels)
    if inference.get("referral_sources"):
        context = ""
        if intent == "assessment":
            context = (f"Mình đang ghi nhận {display}. " if display else "") + (
                "Các dấu hiệu này chưa đủ để xác định bệnh từ hội thoại. Cần đánh giá trực tiếp để làm rõ nguyên nhân.\n\n")
        return (context + "Với các dấu hiệu đã kể, bạn nên liên hệ cơ sở y tế để được khám trong ngày. "
                "Bạn có thể mang theo phần tóm tắt của phiên này.\n\n[Hướng dẫn tham khảo]("
                + inference["referral_sources"][0] + ")")
    profile=conv.get("profile",{})
    if intent == "assessment" and not inference["results"] and _reported_fever_with_throat_pain(conv):
        topic = next(topic for topic in guidance() if topic["id"] == "pharyngitis")
        missing = " Số đo nhiệt độ và diễn tiến từng triệu chứng sẽ giúp làm rõ." if "temperature_c" not in profile else ""
        return (f"Mình đã ghi nhận {display}. Các dấu hiệu này có thể có nhiều nguyên nhân. "
                f"Chỉ dựa vào lời kể, mình chưa đủ căn cứ để xác định bệnh.{missing}\n\n"
                "Vì bạn có đau họng kèm sốt cao, nên liên hệ cơ sở y tế để hỏi về việc đi khám sớm. "
                "Nếu khó thở hoặc không nuốt được, hãy tìm trợ giúp khẩn cấp.\n\n"
                f"[Nguồn NHS]({topic['url']})")
    if age_scope(profile) == "minor" and (inference["results"] or intent in {"assessment", "care"} or current_report(conv)[0]):
        recorded = f"Mình ghi nhận {display}. " if display else ""
        return recorded + "Phạm vi hiện tại là người trưởng thành. Bạn hãy trao đổi với nhân viên y tế nhi khoa về tình trạng này."
    if inference.get("needs_age") and intent in {"assessment", "care"}:
        recorded = f"Mình đã ghi nhận {display}. " if display else ""
        if intent == "assessment":
            recorded += "Dữ kiện hiện có chưa đủ để xác định bệnh. "
        if profile.get("age_unavailable"):
            return recorded + "Ở lượt này mình chỉ có thể trao đổi trong phạm vi thông tin sức khỏe chung."
        if (conv.get("pending_question") or {}).get("field") == "age":
            return recorded + "Phần đối chiếu này chỉ áp dụng cho người trưởng thành."
        return recorded + "Mình cần biết bạn thuộc nhóm tuổi nào để đối chiếu theo bệnh. Bạn vẫn có thể kể thêm hoặc hỏi thông tin chung."
    if not present:
        newly_denied = [code for code in conv["denied_symptoms"] if conv["facts"][code]["turn"] == conv["turn_count"]]
        if newly_denied and intent == "symptoms":
            signs = ", ".join(symptoms_to_vietnamese(newly_denied)).lower()
            return f"Mình ghi nhận bạn nói không có {signs}. Bạn có thể kể thêm nếu còn khó chịu khác."
        resolved=symptoms_to_vietnamese(conv.get("resolved_symptoms",[]))
        if resolved:
            return "Mình đã ghi nhận "+", ".join(resolved)+" đã hết. Hiện bạn còn khó chịu nào khác không?"
        if (conv.get("pending_question") or {}).get("symptom"):
            return "Mình chưa ghi nhận được triệu chứng nào đang có."
        if intent in {"assessment", "care"}:
            return "Mình chưa có triệu chứng đang xảy ra để nhận định. Nếu bạn còn khó chịu, hãy kể dấu hiệu rõ nhất hoặc mang phần tóm tắt phiên đến cơ sở y tế."
        return "Bạn có thể kể điều đang làm bạn khó chịu nhất, bắt đầu từ khi nào và ảnh hưởng sinh hoạt ra sao? Mình sẽ hỏi thêm khi thông tin chưa rõ."
    if rule := inference.get("rule"):
        reply = sourced_reply(conv, inference, rule, intent, text)
        return f"Mình đang ghi nhận {display}.\n\n{reply}" if intent == "assessment" else reply
    new = [code for code in present if conv["facts"][code]["turn"] == conv["turn_count"]]
    incremental = intent == "symptoms" and added_signs and set(present) - set(added_signs)
    displayed = present if intent == "assessment" else (added_signs if incremental else new or present)
    labels = display if intent == "assessment" else ", ".join(symptoms_to_vietnamese(displayed))
    duration = conv["facts"][displayed[0]].get("duration") if len(displayed) == 1 and intent != "assessment" else None
    acknowledgement = "Mình ghi nhận thêm " if incremental else "Mình ghi nhận "
    timing_note = ""
    if duration:
        fact = conv["facts"][displayed[0]]
        already_qualified = re.match(r"^(?:tu|khoang|chung)\b", fold_text(duration), re.I)
        prefix = "" if already_qualified else ("khoảng " if fact.get("time_kind") == "elapsed" else "từ ")
        timing_note = " " + prefix + duration
    lines = [acknowledgement + "**" + labels + "**" + timing_note + "."]
    if intent == "assessment" and not complaint_path(conv):
        lines.append("Các dấu hiệu hiện có chưa đủ để nêu một nguyên nhân cụ thể. "
                     "Nếu triệu chứng kéo dài, tăng lên hoặc ảnh hưởng sinh hoạt, bạn nên đi khám và mang theo tóm tắt phiên này.")
    if profile.get("impact"):
        lines.append("Bạn cho biết tình trạng này " + impact_phrase(profile) + ".")
    path=complaint_path(conv)
    if path:
        context="path:"+path["sources"][0]
        if (conv.get("reply_context")==context and intent=="symptoms"
                and profile.get("abdominal_location")!="bụng dưới bên phải" and not profile.get("pregnant")):
            updates=conv.get("profile_updates",{})
            additions=[]
            for key,label in [("duration","thời gian"),("abdominal_duration","thời gian đau bụng"),
                              ("headache_side","vị trí đau đầu"),("headache_episode","độ dài mỗi cơn"),
                              ("abdominal_location","vị trí đau bụng")]:
                if key in updates:
                    additions.append(label+": "+str(updates[key]))
            if "impact" in updates:
                additions.append(impact_phrase(profile))
            denied=[code for code,fact in conv["facts"].items() if fact["turn"]==conv["turn_count"] and fact["state"]=="absent"]
            if denied:
                additions.append("không có "+", ".join(symptoms_to_vietnamese(denied)))
            if incremental:
                reply = acknowledgement + labels + "."
                if additions:
                    reply += " Đã ghi nhận " + ", ".join(additions) + "."
            else:
                reply = "Đã ghi nhận " + ", ".join(additions) + "." if additions else ""
                if new:
                    added = ", ".join(symptoms_to_vietnamese(new))
                    reply = (reply + " Mình ghi nhận thêm " + added + ".") if reply else f"Đã ghi nhận {added}."
                past_signs = [code for code, fact in conv["facts"].items()
                              if fact["turn"] == conv["turn_count"] and fact.get("temporal") == "past"]
                if not reply and past_signs:
                    names = ", ".join(symptoms_to_vietnamese(past_signs)).lower()
                    reply = f"Mình đã ghi nhận {names} trước đó. Hiện chưa rõ bạn còn gặp tình trạng này không."
                if not reply:
                    reply = ("Mình đã cập nhật tuổi và giữ các triệu chứng bạn đã kể."
                             if {"age", "age_group"} & set(conv.get("profile_updates", {}))
                             else "Thông tin bạn đã cung cấp vẫn được giữ nguyên.")
            if not conv.get("pending_question"):
                reply+="\n\nThông tin hiện có chưa đủ để kết luận một bệnh cụ thể. "+path["seek"]
                reply+="\n[Nguồn NHS]("+path["sources"][0]+")"
            return reply
        conv["reply_context"]=context
        lines.append("**Nhận định hiện tại:** "+path["assessment"])
        if "abdominal_pain" in present and {"headache","dizziness"}&set(present):
            lines.append("Các biểu hiện ở đầu và bụng cần được xem xét cùng nhau, nhưng hiện chưa đủ bằng chứng để quy về một nguyên nhân.")
        if profile.get("abdominal_location")=="bụng dưới bên phải":
            lines.append("Đau bụng khu trú phía dưới bên phải cần được khám sớm, nhất là nếu đau tăng hoặc không hết.")
        lines.extend(["**Bạn có thể làm gì:** "+path["care"],"**Khi nào cần khám:** "+path["seek"],
                      " · ".join("[Nguồn NHS]("+url+")" for url in path["sources"])])
    elif intent != "assessment":
        lines.append("Chưa xác định được một nhóm nguyên nhân đủ phù hợp. Nếu tình trạng kéo dài hoặc cản trở sinh hoạt, bạn nên trao đổi trực tiếp với nhân viên y tế.")
    return "\n\n".join(lines)
