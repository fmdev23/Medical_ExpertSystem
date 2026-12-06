"""Conversation facts; explicit latest assertions override earlier states."""
import re
from nlp import assertion_clauses, extract_symptoms_with_context, factual_text, fold_assertions, symptoms_to_vietnamese


REPORT_STATES = {
    "reported": "Tự báo",
    "suspected": "Đang nghi ngờ",
    "test_positive": "Báo xét nghiệm dương tính",
    "clinician_reported": "Báo đã được chẩn đoán",
    "test_negative": "Báo xét nghiệm âm tính",
    "denied": "Đã đính chính",
    "past": "Từng mắc hoặc đã khỏi",
}
ACTIVE_REPORTS = {"reported", "suspected", "test_positive", "clinician_reported", "test_negative"}
FACT_STATE_LABELS = {"present": "Đang có", "absent": "Không có", "resolved": "Đã hết", "unknown": "Chưa rõ"}


def reported_condition_updates(text, conv, definitions):
    """Capture what the user says about a condition and its evidence separately."""
    folded = re.sub(r"[-‐‑–—]", " ", fold_assertions(re.sub(r"\bvì\b", ",", text, flags=re.I)))
    pending = (conv.get("pending_question") or {}).get("condition")
    updates = {}
    for clause in assertion_clauses(folded):
        matched = [code for code, details in definitions.items()
                   if any(re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", clause) for alias in details["aliases"])]
        negative_test = re.search(r"\bam tinh\b", clause)
        positive_test = re.search(r"\bduong tinh\b|\b(?:test|que thu) (?:len |ra )?(?:2|hai) vach\b", clause)
        clinician = re.search(r"\b(?:duoc chan doan|bac si (?:bao|noi|xac nhan|chan doan|ket luan))\b", clause)
        uncertain = re.search(r"\b(?:nghi|so minh|co the|khong biet|chua chac|co phai|hinh nhu|hay|hoac)\b", clause)
        unconfirmed = re.search(r"\b(?:chua|khong) (?:co |duoc )?(?:ket qua|chan doan|xac nhan|"
                                r"(?:(?:duoc )?bac si )?(?:noi|bao|xac nhan|chan doan|ket luan)|"
                                r"(?:test|xet nghiem|que thu)|duong tinh|am tinh)\b", clause)
        past = re.search(r"\b(?:tung (?:bi|mac)|truoc day|nam ngoai|da khoi|het benh)\b", clause)
        denial = re.search(r"\b(?:khong (?:co )?(?:bi|mac|phai)|khong con (?:bi|mac)|loai tru|noi nham|noi lon)\b", clause)
        is_question = text.rstrip().endswith("?") and folded.rstrip(" ?").endswith(clause.strip())
        if past and matched and not is_question:
            state = "past"
        elif uncertain or unconfirmed or (matched and is_question):
            state = "suspected"
        elif negative_test:
            state = "test_negative"
        elif positive_test:
            state = "test_positive"
        elif denial and matched:
            state = "denied"
        elif clinician:
            state = "clinician_reported"
        elif matched and re.search(r"\b(?:bi|mac|dinh|nhiem|dang co)\b", clause):
            state = "reported"
        else:
            continue
        if len(matched) > 1 and state in {"test_positive", "test_negative", "clinician_reported"}:
            continue  # One result may not refer to every condition mentioned in this clause.
        short_test = re.fullmatch(r"\s*(?:(?:toi|tui|minh|em) )?(?:(?:test|xet nghiem|que thu) )?(?:len |ra )?"
                                  r"(?:duong tinh|am tinh|(?:2|hai) vach)(?: roi)?\s*", clause)
        short_clinician = re.fullmatch(r"\s*(?:(?:toi|tui|minh|em) )?(?:da )?(?:duoc chan doan|"
                                       r"bac si (?:xac nhan|chan doan))(?: roi)?\s*", clause)
        if not matched and not is_question and ((state in {"test_positive", "test_negative"} and short_test)
                                                or (state == "clinician_reported" and short_clinician)):
            if pending in definitions:
                matched = [pending]
            else:
                active = [code for code, report in conv.get("reported_conditions", {}).items()
                          if report["state"] in ACTIVE_REPORTS]
                if len(active) == 1:
                    matched = active
        for code in matched:
            updates[code] = {"state": state, "turn": conv["turn_count"]}
    return updates


def reported_condition_views(conv, definitions):
    return [{"id": code, "name": definitions[code]["name"], "state": item["state"],
             "label": REPORT_STATES[item["state"]]}
            for code, item in conv.get("reported_conditions", {}).items()
            if code in definitions and item["state"] in REPORT_STATES]


def new_conversation():
    return {"confirmed_symptoms": [], "denied_symptoms": [], "resolved_symptoms": [],
            "intensities": {}, "mention_counts": {}, "turn_count": 0,
            "asked_questions": [], "pending_question": None, "facts": {}, "unknown_symptoms": [],
            "method": "auto", "profile": {}, "messages": [], "reported_conditions": {}}


def dialogue_phrase(text):
    """Normalize a short turn without touching the original user message."""
    folded = " ".join(fold_assertions(text).strip(" .!?,…").split())
    return re.sub(r"\s+(?:a|nha|nhe|nghen|nhe nha|ha|thoi)+$", "", folded)


def stated_age(text, *, bare=False):
    """Only current, self-scoped statements; numbers alone require an age question."""
    report = factual_text(text)
    phrase = dialogue_phrase(report)
    if bare and not report.rstrip().endswith("?") and re.fullmatch(r"\d{1,3}", phrase):
        age = int(phrase)
        return age if age <= 120 else None
    for part in re.split(r"[.,;!]|(?<=\?)|\b(?:nhung|hien tai|bay gio)\b", fold_assertions(report)):
        match = re.match(r"\s*(?:(?:nam nay|nay|da|vua tron|tron)\s+)*(?:(?:toi|tui|minh|em|chau|con)"
                         r"\s+(?:(?:nam nay|da|moi|vua tron|tron|duoc)\s+)*)?(\d{1,3})\s+tuoi\b", part)
        if not match:
            continue
        tail = part[match.end():].strip()
        ambiguous = re.match(r"(?:\?|\b(?:ha|chua|hay|hoac|hoi do|luc do|nam ngoai|nam sau|tro len|"
                             r"(?:co )?dung khong|(?:co )?phai khong)\b)", tail)
        if not ambiguous and int(match[1]) <= 120:
            return int(match[1])
    return None


SHORT_ANSWERS = {
    "confirmed": {"co", "dung", "dung roi", "vang", "yes", "co bi", "co luon", "cung co"},
    "denied": {"khong", "no", "khong co", "hong", "hong co", "chua co"},
    "resolved": {"da het", "het roi", "khong con", "da khoi", "dut roi", "hong con"},
    "unknown": {"chua ro", "chua biet", "khong ro", "khong biet", "khong biet nua", "hong ro",
                "hong biet", "hong biet nua", "khong nho nua", "hong nho nua"},
}


def short_answer_state(text):
    phrase = re.sub(r"^da(?:\s*[,;]\s*|\s+)", "", dialogue_phrase(text))
    phrase = re.sub(r"^(?:toi|tui|minh|em) ", "", phrase)
    return next((state for state, choices in SHORT_ANSWERS.items() if phrase in choices), None)


def dialogue_move(text):
    phrase = dialogue_phrase(text)
    phrase = re.sub(r"^(?:ua|da)(?:\s*[,;]\s*|\s+)(?=\S)", "", phrase)
    personal = re.sub(r"^(?:toi|tui|minh|em) ", "", phrase)
    if personal in {"a", "ah", "alo", "a lo", "da", "uh", "u", "um", "o", "oke", "ok", "okay", "vay do", "hieu roi", "biet roi"}:
        return "acknowledgement"
    if re.fullmatch(r"(?:(?:y ban|y la|vay|cai do|the) (?:la )?(?:gi|sao)(?: vay| ta)?|"
                    r"(?:dua vao|dua vo|can cu vao) (?:dau|gi)(?: ma noi vay| vay)?(?: ban)?|"
                    r"(?:ban )?(?:dang )?hoi (?:chi|gi)(?: vay)?|sao (?:ban )?hoi vay|tai sao lai nhu vay)", phrase):
        return "explanation"
    trend = re.sub(r"^(?:thay |cam thay )", "", personal)
    if re.fullmatch(r"(?:van vay|cung vay(?: ha)?|y chang(?: cu)?|nhu cu|van nhu cu|chua thay doi|chua do(?: hon)?)", trend):
        return "unchanged"
    if re.fullmatch(r"(?:do(?: hon)?(?: chut)?(?: roi)?|bot(?: chut| nhieu)?(?: roi)?|con chut|nang (?:hon|them)|te hon|kho chiu hon)", trend):
        return "progress"
    if re.fullmatch(r"(?:khong (?:biet|ro)(?: nua| noi sao)?|hong (?:biet|ro)(?: nua| noi sao)?|"
                    r"chang biet noi sao|kho noi qua|ky ky(?: sao)?|kho chiu qua|khong on(?: lam)?|sao sao ay)", trend):
        return "vague"
    return None


def understand_turn(text, conv, method="dictionary", *, excluded_terms=(), allow_implicit=True):
    answer = fold_assertions(re.sub(r"^\s*dạ(?:\s*,\s*|\s+)", "", text, flags=re.I)).strip(" .!?…")
    answer = re.sub(r"^da\s*,\s*", "", answer)
    pending = conv.get("pending_question")
    recent_turn = max((fact["turn"] for fact in conv["facts"].values()), default=-1)
    other_subject_since = conv.get("last_other_report", -1) > recent_turn
    phrase = dialogue_phrase(answer)
    if allow_implicit and re.fullmatch(
            r"(?:(?:toi|tui|minh|em) )?(?:(?:toi gio|den gio|(?:hom |bua )?nay|gio|bay gio) )?"
            r"(?:(?:da )?het(?: han| tron)?|da khoi|dut)(?: roi)?", phrase):
        active = [code for code, fact in conv["facts"].items()
                  if fact["turn"] == recent_turn and fact["state"] == "present"]
        if not other_subject_since and len(active) == 1 and conv["turn_count"] - recent_turn <= 4:
            conv["pending_question"] = None
            return {"resolved": active, "intensities": {}}
        if active or other_subject_since or phrase not in {"het roi", "da het", "da khoi", "dut roi"}:
            return {"ambiguous_reference": True, "intensities": {}}
    short=None
    if allow_implicit and pending and pending.get("symptom") and not other_subject_since:
        head=re.split(r"[,;]|\bnhung\b",answer,maxsplit=1)[0].strip()
        if short := short_answer_state(head):
            conv["pending_question"] = None
            if answer == head:
                result = {state: [] for state in SHORT_ANSWERS}
                result["intensities"] = {}
                result[short] = [pending["symptom"]]
                return result
    if method=="auto":
        from chatbot import understand_automatic
        result=understand_automatic(text,conv)
    elif method=="dictionary":
        result=extract_symptoms_with_context(text, excluded_terms=excluded_terms)
    else:
        from assertion_model import analyse
        analysis=analyse(text,method)
        if analysis["status"]!="ready":
            return {"confirmed":[],"denied":[],"resolved":[],"unknown":[],"intensities":{},"model_error":analysis["status"]}
        result=analysis["extraction"]
    codes=[code for field in SHORT_ANSWERS for code in result.get(field,[])]
    if short and pending["symptom"] not in codes:
        result.setdefault(short,[]).append(pending["symptom"])
    if pending and pending.get("symptom") in codes:
        conv["pending_question"]=None
    return result



def merge_facts(conv, result):
    """Maintain one canonical state per concept; views are derived, never parallel."""
    states = [("present", "confirmed"), ("absent", "denied"), ("resolved", "resolved"), ("unknown", "unknown")]
    past_only = {m["code"] for m in result.get("mentions", ())
                 if m.get("temporal") == "past" and m["state"] == "unknown"}
    for state, key in states:
        for code in result.get(key, []):
            if state == "unknown" and code in past_only and code in conv["facts"]:
                continue
            conv["facts"][code] = {"state": state, "turn": conv["turn_count"]}
            if state == "present":
                conv["intensities"][code] = result.get("intensities", {}).get(code, 1.0)
            else:
                conv["intensities"].pop(code, None)
            if code == "fever" and state in {"absent", "resolved", "unknown"} and "high_fever" in conv["facts"]:
                conv["facts"]["high_fever"] = {"state": state, "turn": conv["turn_count"]}
                conv["intensities"].pop("high_fever", None)
    for field, state in [("confirmed_symptoms", "present"), ("denied_symptoms", "absent"), ("resolved_symptoms", "resolved"), ("unknown_symptoms", "unknown")]:
        conv[field] = [code for code, fact in conv["facts"].items() if fact["state"] == state]


def pick_question(conv, inference, *, only_if_close=False):
    if only_if_close and (len(inference.get("results",[]))<2 or not inference.get("uncertain")):
        conv["pending_question"]=None
        return None
    if conv.get("pending_question"):
        return conv["pending_question"]
    from engine import get_all_rules, DEMO_DISEASES
    known = set(conv["facts"])
    asked = set(conv["asked_questions"])
    scope_rules = [r for r in get_all_rules() if r["disease"] in DEMO_DISEASES]
    results = inference.get("results", [])
    if results:
        target_codes = {r["disease"] for r in results[:3]}
        rules = [r for r in scope_rules if r["disease"] in target_codes]
    else:
        present = set(conv["confirmed_symptoms"])
        rules = [r for r in scope_rules if present & set(r.get("if_all", []))]
    if not conv["confirmed_symptoms"] or len([code for code in asked if not code.startswith("field:")]) >= 5:
        return None
    candidates = {}
    for rule in rules:
        for code in rule.get("if_all", []) + rule.get("if_any", []):
            if code not in known and code not in asked:
                candidates[code] = candidates.get(code, 0) + 1
    if only_if_close:
        candidates={code:count for code,count in candidates.items() if count<len(rules)}
    if not candidates:
        conv["pending_question"]=None
        return None
    # Prefer a symptom that separates some rather than all candidate rules.
    code = min(candidates, key=lambda c: (abs(candidates[c] / max(1,len(rules)) - .5), c))
    label = symptoms_to_vietnamese([code])[0]
    question = {"kind":"differential" if only_if_close else "legacy", "symptom": code, "text": f"Hiện bạn có {label.lower()} không?",
                "reason": "Dấu hiệu này giúp phân biệt các khả năng có biểu hiện gần nhau. Bạn có thể gõ câu trả lời hoặc kể thêm điều khác."}
    conv["pending_question"] = question
    conv["asked_questions"].append(code)
    return question
