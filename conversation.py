"""Conversation facts; explicit latest assertions override earlier states."""
import re
import unicodedata
from nlp_text import TextView, search_view
from nlp import (DIFFICULTY_SWALLOWING, SYMPTOM_DISPLAY, assertion_clauses, extract_symptoms_with_context, factual_text,
                 fold_assertions, reports_normal_swallowing, symptoms_to_vietnamese, visible_symptom_codes)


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
SHORT_TEST_RESULT = re.compile(
    r"\s*(?:(?:toi|tui|minh|em) )?(?:(?:test|xet nghiem|que thu) )?(?:len |ra )?"
    r"(?:duong tinh|am tinh|(?:2|hai) vach)(?: roi)?\s*"
)


def test_result_fragment(text):
    return bool(SHORT_TEST_RESULT.fullmatch(dialogue_phrase(text)))


def reported_condition_updates(text, conv, definitions, *, allow_reference=True):
    """Capture what the user says about a condition and its evidence separately."""
    clean = condition_terms(text, definitions)
    folded = re.sub(r"[-‐‑–—]", " ", fold_assertions(re.sub(r"\bvì\b", ",", clean, flags=re.I)))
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
        short_test = SHORT_TEST_RESULT.fullmatch(clause)
        short_clinician = re.fullmatch(r"\s*(?:(?:toi|tui|minh|em) )?(?:da )?(?:duoc chan doan|"
                                       r"bac si (?:xac nhan|chan doan))(?: roi)?\s*", clause)
        if allow_reference and not matched and not is_question and (
                (state in {"test_positive", "test_negative"} and short_test)
                or (state == "clinician_reported" and short_clinician)):
            if pending in definitions:
                matched = [pending]
            else:
                active = [code for code, report in conv.get("reported_conditions", {}).items()
                          if report["state"] in ACTIVE_REPORTS and report["turn"] == conv["turn_count"] - 1]
                if len(active) == 1:
                    matched = active
        for code in matched:
            updates[code] = {"state": state, "turn": conv["turn_count"]}
    return updates


def condition_terms(text, definitions):
    """Giữ tên viết không dấu, loại từ có dấu khác tên bệnh một từ."""
    canonical = {}
    for details in definitions.values():
        name = details["name"].casefold()
        key = fold_assertions(name)
        if " " not in key and key in details["aliases"]:
            canonical[key] = name
    def disambiguate(match):
        word = match[0]
        literal = unicodedata.normalize("NFC", word).casefold()
        key = fold_assertions(literal)
        expected = canonical.get(key)
        return " " * len(word) if expected and literal not in {key, expected} else word
    return re.sub(r"\b[^\W\d_]+\b", disambiguate, text)


def reported_condition_views(conv, definitions):
    return [{"id": code, "name": definitions[code]["name"], "state": item["state"],
             "label": REPORT_STATES[item["state"]]}
            for code, item in conv.get("reported_conditions", {}).items()
            if code in definitions and item["state"] in REPORT_STATES]


def new_conversation():
    return {"confirmed_symptoms": [], "denied_symptoms": [], "resolved_symptoms": [],
            "intensities": {}, "mention_counts": {}, "turn_count": 0,
            "asked_questions": [], "pending_question": None, "facts": {}, "unknown_symptoms": [],
            "method": "auto", "profile": {}, "messages": [], "reported_conditions": {}, "last_results": []}


_QUESTION_FIELDS = {"duration": "onset", "abdominal_duration": "onset", "onset": "onset",
                    "total_duration": "duration", "headache_side": "location", "abdominal_location": "location",
                    "location": "location", "headache_episode": "episode_duration", "episode_duration": "episode_duration",
                    "severity": "severity", "frequency": "frequency"}


def question_context(conv):
    """Read the stored question identity. Old SQLite sessions are adopted on the next write."""
    question = conv.get("pending_question")
    if not question:
        return None
    key = [question.get(part) for part in ("kind", "field", "symptom", "target_symptom", "text")]
    old = conv.get("question_context") or {}
    status = "paused" if conv.get("pending_paused") else "active"
    if key == old.get("key"):
        return {**old, "status": status}
    field = question.get("field") or "detail"
    kind = "presence" if question.get("symptom") else _QUESTION_FIELDS.get(field, field)
    target = question.get("target_symptom") or question.get("symptom")
    if not target and field.startswith(("headache_", "abdominal_")):
        target = "headache" if field.startswith("headache_") else "abdominal_pain"
    if not target and kind in _QUESTION_FIELDS.values():
        active = visible_symptom_codes(conv.get("pending_topics") or conv["confirmed_symptoms"])
        if len(active) == 1:
            target = active[0]
    turn = conv["turn_count"]
    return {"id": f"q{turn}", "key": key, "field": kind, "target": target if target in SYMPTOM_DISPLAY else None,
            "created_turn": turn, "status": status}


def sync_question_context(conv, previous, *, answered=False):
    current = question_context(conv)
    if previous and (not current or current["key"] != previous["key"]):
        conv["last_question"] = {"id": previous["id"], "field": previous["field"], "target": previous["target"],
                                 "created_turn": previous["created_turn"], "closed_turn": conv["turn_count"],
                                 "status": "answered" if answered else ("superseded" if current else "closed")}
    if current:
        conv["question_context"] = current
    else:
        conv.pop("question_context", None)
    return current


def dialogue_phrase(text):
    """Normalize a short turn without touching the original user message."""
    folded = " ".join(fold_assertions(text).strip(" .!?,…").split())
    return re.sub(r"\s+(?:a|nha|nhe|nghen|nhe nha|ha|thoi)+$", "", folded)


def age_scope(profile):
    """Read the current eligibility without creating a numeric age."""
    if (age := profile.get("age")) is not None:
        return "adult" if age >= 18 else "minor"
    return profile.get("age_group", "unknown")


_AGE_DIGITS = {name: n for n, name in enumerate("khong mot hai ba bon nam sau bay tam chin".split())}
_AGE_DIGITS.update(tu=4, lam=5)
_AGE_PERSON = r"(?:toi|tui|minh|em|chau|con)"


def _age_number(words):
    """Đọc số trong một cụm đã xác định là câu khai tuổi."""
    if re.fullmatch(r"\d{1,3}", words):
        value = int(words)
        return value if value <= 120 else None
    tokens = words.split()
    if "muoi" not in tokens:
        return _AGE_DIGITS.get(words) if words not in {"tu", "lam", "khong"} else None
    tens = tokens.index("muoi")
    if tens > 1 or len(tokens) > tens + 2:
        return None
    multiple = _AGE_DIGITS.get(tokens[0], 0) if tens else 1
    units = _AGE_DIGITS.get(tokens[-1]) if len(tokens) == tens + 2 else 0
    if units is not None and multiple >= (2 if tens else 1):
        return multiple * 10 + units
    return None


def stated_age(text, *, bare=False, known=None):
    """Chỉ đọc số rời khi đang chờ tuổi hoặc có lời đính chính rõ."""
    report = factual_text(text)
    values = set()
    bare = bare and not re.search(r"[,.;!?]", re.sub(r"^da, *", "", fold_assertions(report).strip(" .!")))
    for part in re.split(r"[;!]|(?<=\?)|(?<!\d)[.,]|[.,](?!\d)|\b(?:nhung|hien tai|bay gio)\b",
                         fold_assertions(report)):
        part = re.sub(r"^(?:(?:a|da|ua|xin loi|rieng|ve phan) )+", "", part.strip())
        if not part or part.endswith("?"):
            continue
        part = re.sub(r"^(?:nam nay|nay) ", "", part)
        person = re.match(_AGE_PERSON + " ", part)
        if person:
            part = part[person.end():]
        correction = re.fullmatch(r"(\d{1,3})(?: tuoi)? chu khong phai (\d{1,3})(?: tuoi)?", part)
        if correction and (person or bare or known == int(correction[2])):
            part = correction[1] + " tuoi"
        age_frame = re.match(r"nam nay |(?:moi |vua )?tron ", part)
        part = re.sub(r"^(?:(?:nam nay|da|moi|vua tron|tron|duoc) )+", "", part)
        quantity, unit, tail = part.partition(" tuoi")
        if unit:
            if tail and (not tail.startswith(" ") or re.match(
                    r" (?:ha|chua|hay|hoac|hoi do|luc do|nam ngoai|nam sau|tro len|tro xuong|"
                    r"den|thang|tuan|truoc|cach day|hoi (?:nam|thang|tuan)|(?:co )?(?:dung|phai) khong)\b", tail)):
                continue
        elif bare or (age_frame and person):
            quantity = re.sub(r"(?:t| roi| nha| nghen| a)$", "", quantity)
            if not quantity.isdigit() and "muoi" not in quantity:
                continue
        else:
            continue
        if (value := _age_number(quantity)) is not None:
            values.add(value)
    return values.pop() if len(values) == 1 else None


def age_statement(text, profile, *, awaiting=False, confirm_group=False, in_medical_context=False):
    """Store an exact age, an explicit group, or a choice to defer the question."""
    report = factual_text(text)
    # Chỉ xét phần đính chính, không suy ra tuổi từ con số bị bác bỏ.
    parts = re.split(r"\b(?:thật ra|that ra|thực ra|thuc ra|đính chính|dinh chinh|nói nhầm|noi nham)\b",
                     report, flags=re.I)
    correction = len(parts) > 1 and re.search(r"\b(?:tuoi|truong thanh|nguoi lon|\d{1,3})\b",
                                               fold_assertions(parts[-1]))
    if correction:
        report = parts[-1].strip(" ,")
    phrase = dialogue_phrase(report)
    has_question = report.rstrip().endswith("?")
    # So sánh các mệnh đề cùng chủ thể trước khi chấp nhận một con số.
    parts = re.split(r"[,;.!]|\b(?:nhung|hien tai|bay gio|va)\b", phrase)
    if not has_question:
        groups = [_age_group(part.strip(), awaiting, revoke=True) for part in parts]
        explicit = {g["age_group"] for g in groups if "age_group" in g}
        exact = stated_age(report)
        if exact is not None:
            explicit.add("adult" if exact >= 18 else "minor")
        if len(explicit) > 1:
            return {"age_unavailable": "unsure"}
        if re.search(r"\b(?:khong|chua|chang) (?:con )?chac(?: chan)? (?:minh |toi |tui |em )?(?:la )?"
                     r"(?:nguoi (?:lon|truong thanh)|(?:da )?du (?:18|muoi tam) tuoi)\b", phrase):
            return {"age_unavailable": "unsure"}
        if re.search(r"\b\d{1,3} (?:hay|hoac)(?: la)? \d{1,3} tuoi\b", phrase):
            return {"age_unavailable": "unsure"}
        denied = re.search(r"\bkhong phai (?:la )?(\d{1,3}) tuoi\b", phrase)
        if denied and profile.get("age") == int(denied[1]) and not explicit and exact is None:
            return {"age_unavailable": "unsure"}
    # Hai mệnh đề tự khai khác nhau không tạo được một tuổi duy nhất.
    # Chỉ xét số kèm đơn vị sau khi đã tách chủ thể và lời đính chính.
    declared = {v for part in re.split(r"[,;.!]|\b(?:va|hoac|hay)(?: la)?\b", phrase)
                if "tuoi" in part and (v := stated_age(part.strip())) is not None}
    if not has_question and (len(declared) > 1 or re.search(
            r"\b(?:chua|khong|chang) (?:chac|ro|biet)(?: chan)? (?:la |minh |minh la )?"
            r"(?:nguoi (?:lon|truong thanh)|truong thanh|(?:da )?du (?:18|muoi tam) tuoi)\b", phrase)):
        return {"age_unavailable": "unsure"}
    if (not has_question and re.search(
            r"\b(?:khong (?:nho|chac|ro)|hinh nhu|co le|chac la)\b[^,;.!?]{0,32}\b\d{1,3} tuoi\b", phrase)):
        return {"age_unavailable": "unsure"}
    if re.search(r"\b\d+ tuoi (?:va|hay|hoac) \d+ tuoi\b", phrase):
        return {"age_unavailable": "unsure"}
    if (age := stated_age(report, bare=awaiting, known=profile.get("age"))) is not None:
        return {"age": age}
    if has_question:
        return {}
    short = short_answer_state(phrase)
    if confirm_group and short in {"confirmed", "denied"}:
        return {"age_group": "adult" if short == "confirmed" else "minor"}
    if (re.search(r"\b(?:khong (?:muon|tien) (?:noi|khai|cho biet|tra loi)(?: ro| ve)? tuoi|"
                  r"(?:xin )?giu kin tuoi|bo qua (?:cau hoi |chuyen )?tuoi|"
                  r"dung hoi(?: them)?(?: ve)? tuoi(?: cua)? (?:toi|tui|minh|em)\b|"
                  r"tuoi (?:thi )?(?:(?:toi|tui|minh|em) )?(?:xin giu kin|(?:xin )?khong (?:muon|tien) (?:noi|khai)))\b", phrase)
            or (awaiting and re.fullmatch(r"(?:(?:toi|tui|minh|em) )?khong (?:muon|tien) (?:noi|tra loi)(?: dau)?", phrase))
            or ((awaiting or in_medical_context) and re.search(
                r"\bchua (?:muon|tien) (?:noi|khai|cho biet)(?: ro)? tuoi\b", phrase))):
        return {"age_unavailable": "declined"}
    if (re.search(r"\b(?:khong nho(?: ro)?|khong biet|khong chac|chua ro) (?:chinh xac )?(?:bao nhieu )?tuoi\b", phrase)
            or (awaiting and (short == "unknown" or re.fullmatch(
                r"(?:(?:toi|tui|minh|em) )?khong (?:nho|ro|chac)(?: ro)? chinh xac", phrase)))):
        return {"age_unavailable": "unsure"}
    groups = [_age_group(part.strip(), awaiting, revoke=age_scope(profile) != "unknown")
              for part in re.split(r"[,;.!]|\b(?:nhung|hien tai|bay gio|va)\b", phrase)]
    recognized = [group for group in groups if group]
    if recognized:
        return recognized[0] if all(g == recognized[0] for g in recognized) else {"age_unavailable": "unsure"}
    if correction and "tuoi" in phrase and re.search(r"\b(?:khoang|tam|co|khong phai) \d+", phrase):
        return {"age_unavailable": "unsure"}
    return {}


def _age_group(phrase, awaiting, *, revoke):
    prefix = rf"(?:(?:a|da) )?(?:{_AGE_PERSON} )?"
    span = re.fullmatch(prefix + r"(?:tuoi )?(?:(?:tu|khoang|tam) )?(\d{1,3})\s*(?:den|toi|[-–])\s*(\d{1,3}) tuoi", phrase)
    if span:
        lower, upper = map(int, span.groups())
        if 0 <= lower < upper <= 120 and (lower >= 18 or upper < 18):
            return {"age_range": [lower, upper], "age_group": "adult" if lower >= 18 else "minor"}
        if revoke and lower < 18 <= upper <= 120:
            return {"age_unavailable": "unsure"}
        return {}
    if re.fullmatch(prefix + r"(?:da )?(?:(?:la )?(?:nguoi lon|nguoi truong thanh)|truong thanh|"
                    r"du (?:18|muoi tam)(?: tuoi)?)(?: roi)?", phrase):
        return {"age_group": "adult"}
    if re.fullmatch(prefix + r"(?:chua (?:du )?(?:18|muoi tam)(?: tuoi)?|chua thanh nien|chua truong thanh)", phrase):
        return {"age_group": "minor"}
    if re.fullmatch(prefix + r"(?:18|muoi tam) tuoi tro len", phrase):
        return {"age_group": "adult"}
    boundary = re.fullmatch(prefix + r"(?:da )?(ngoai|hon|tren|lon hon|qua|duoi|chua den|tu) "
                            r"(\d{1,3}|muoi tam)( tuoi)?( tro len| tro xuong)?(?: roi)?", phrase)
    if boundary:
        relation, amount, unit, direction = boundary.groups()
        limit = _age_number(amount)
        if limit is None or not (awaiting or unit or (limit == 18 and phrase.endswith(" roi"))):
            return {}
        if relation == "tu":
            if direction == " tro len" and limit >= 18:
                return {"age_group": "adult"}
        elif not direction:
            if relation in {"duoi", "chua den"}:
                if 0 < limit <= 18:
                    return {"age_group": "minor"}
            elif 18 <= limit < 120:
                return {"age_group": "adult"}
    return {}


SHORT_ANSWERS = {
    "confirmed": {"co", "co roi", "dung", "dung roi", "vang", "yes", "co bi", "co luon", "cung co"},
    "denied": {"khong", "no", "khong co", "hong", "hong co", "chua co"},
    "resolved": {"da het", "het roi", "khong con", "da khoi", "dut roi", "hong con"},
    "unknown": {"chua ro", "chua biet", "khong ro", "khong biet", "khong biet nua", "hong ro",
                "hong biet", "hong biet nua", "khong nho", "khong chac", "khong nho nua", "hong nho nua", "khong nho ro", "khong nho ro nua", "khong nho ro dau"},
}


def short_answer_state(text):
    phrase = re.sub(r"^(?:da|u)(?:\s*[,;]\s*|\s+)", "", dialogue_phrase(text))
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
    if re.fullmatch(r"(?:cai|chuyen|vu|cau) (?:vua (?:noi|nay)|hoi nay|luc nay|nay|do|kia)(?: do| day)?", personal):
        return "reference"
    trend = re.sub(r"^(?:(?:gio|bay gio|hom nay|nay|hien tai) )?(?:thay |cam thay )?", "", personal)
    if re.fullmatch(r"van con|(?:van )?chua (?:het|khoi|dut)(?: han)?", trend):
        return "ongoing"
    if re.fullmatch(r"(?:van vay|cung vay(?: ha)?|y chang(?: cu)?|nhu cu|van nhu cu|chua thay doi|chua do(?: hon)?)", trend):
        return "unchanged"
    if re.fullmatch(r"(?:do(?: hon| nhieu| nhieu hon)?(?: (?:chut|ti))?|bot(?: chut| nhieu)?|"
                    r"con chut|nang (?:hon|them)|te hon|kho chiu hon|(?:cung )?hoi hoi)(?: roi)?", trend):
        return "progress"
    if re.fullmatch(r"(?:cung )?(?:(?:khong|hong) (?:biet|ro)(?: (?:noi|ta|ke) sao)?(?: nua)?|"
                    r"khong nho(?: ro)?(?: dau| nua)?|chang biet noi sao|kho noi qua|ky ky(?: sao)?|kho chiu qua|khong on(?: lam)?|sao sao ay)", trend):
        return "vague"
    return None


def understand_turn(text, conv, method="dictionary", *, excluded_terms=(), allow_implicit=True):
    answer = fold_assertions(re.sub(r"^\s*dạ(?:\s*,\s*|\s+)", "", text, flags=re.I)).strip(" .!?…")
    answer = re.sub(r"^da\s*,\s*", "", answer)
    pending = conv.get("pending_question")
    recent_turn = max((fact["turn"] for fact in conv["facts"].values()), default=-1)
    other_subject_since = conv.get("last_other_report", -1) > recent_turn
    phrase = dialogue_phrase(answer)
    # Chỉ nhận lựa chọn về cơ thể ngay sau câu hỏi phân biệt hai nghĩa của “mệt”.
    if (allow_implicit and (conv.get("last_dialogue_outcome") or {}).get("action") == "fatigue_question"
            and (re.fullmatch(r"(?:met )?trong nguoi(?: thoi| a)?", phrase)
                 or (re.fullmatch(r"(?:met )?co the(?: thoi| a)?", phrase)
                     and "cơ thể" in unicodedata.normalize("NFC", text.lower())))):
        return {"confirmed": ["fatigue"], "intensities": {}}
    if allow_implicit and re.fullmatch(
            r"(?:(?:toi|tui|minh|em) )?(?:(?:toi gio|den gio|(?:hom |bua )?nay|gio|bay gio) )?"
            r"(?:(?:da )?het(?: han| tron)?|da khoi|dut)(?: roi)?", phrase):
        active = [code for code, fact in conv["facts"].items()
                  if fact["turn"] == recent_turn and fact["state"] == "present"]
        if (not other_subject_since and len(active) == len(conv["confirmed_symptoms"]) == 1
                and conv["turn_count"] - recent_turn <= 4):
            conv["pending_question"] = None
            return {"resolved": active, "intensities": {}}
        if active or other_subject_since or phrase not in {"het roi", "da het", "da khoi", "dut roi"}:
            return {"ambiguous_reference": True, "intensities": {}}
    short=None
    if allow_implicit and pending and pending.get("symptom") and not other_subject_since:
        head=re.split(r"[,;]|\bnhung\b",answer,maxsplit=1)[0].strip()
        # “Chưa” answers whether an event occurred, including a vomiting question.
        if short := ("denied" if head == "chua" and pending.get("symptom") == "vomiting" else short_answer_state(head)):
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
    sleep = conv["facts"].get("restlessness", {})
    if ("restlessness" in conv["confirmed_symptoms"] or "restlessness" in result.get("confirmed", ())
            or (sleep.get("temporal") == "past" and sleep.get("turn") == conv["turn_count"] - 1
                and not other_subject_since)):
        view = search_view(TextView.from_text(factual_text(text)))
        recovery = re.search(r"(?:^|[.,;!]\s*|\b(?:nhung|gio) )(?:(?:toi|tui|minh|em|da) )*"
                             r"(ngu ngon (?:tro )?lai)(?: roi)?[.! ]*$", view.text)
        if recovery and not text.rstrip().endswith("?"):
            for field in SHORT_ANSWERS:
                result[field] = [c for c in result.get(field, ()) if c != "restlessness"]
            result["resolved"].append("restlessness")
            span = view.span(*recovery.span(1))
            mention = dict(code="restlessness", state="resolved", temporal="current", span=span, clause_span=span,
                           context=recovery[0], intensity=1.0, severity="unspecified")
            result["mentions"] = [m for m in result.get("mentions", ()) if m["code"] != "restlessness"] + [mention]
            result.setdefault("all_mentions", []).append(mention)
    if (DIFFICULTY_SWALLOWING in conv["confirmed_symptoms"]
            and not any(DIFFICULTY_SWALLOWING in result.get(field, ()) for field in ("confirmed", "denied", "resolved"))
            and reports_normal_swallowing(text)):
        result["unknown"] = [code for code in result.get("unknown", ()) if code != DIFFICULTY_SWALLOWING]
        result.setdefault("resolved", []).append(DIFFICULTY_SWALLOWING)
    codes=[code for field in SHORT_ANSWERS for code in result.get(field,[])]
    if short and pending["symptom"] not in codes:
        result.setdefault(short,[]).append(pending["symptom"])
    if pending and pending.get("symptom") in codes:
        only_past = any(m["code"] == pending["symptom"] and m.get("temporal") == "past"
                        and m["state"] == "unknown" for m in result.get("mentions", ()))
        if not only_past:
            conv["pending_question"]=None
    return result



CORRECTION_CUE = re.compile(r"\b(?:noi (?:nham|lon|lai)|dinh chinh|y (?:toi|tui|minh|em) la|(?:thuc|that) ra|xin loi)\b")
BOWEL_ACTION = r"(?:di (?:ngoai|cau|tieu tien))"


def bowel_observation(text, conv, understood, *, allow_reference=True):
    """Ghi số lần/tính chất phân và chỉ đính chính facts khi có tham chiếu rõ."""
    phrase = dialogue_phrase(factual_text(text))
    if not phrase or (text.rstrip().endswith("?") and not re.search(r"\b(?:toi|tui|minh|em)\b", phrase)):
        return {}
    bowel = {}
    if re.search(r"\bphan (?:van |thi |la )?(?:binh thuong|thanh khuon)\b", phrase):
        bowel["bowel_form"] = "bình thường"
    if re.search(rf"\b(?:it (?:khi )?{BOWEL_ACTION}|{BOWEL_ACTION} it(?: hon)?|"
                 rf"khong {BOWEL_ACTION} (?:thuong(?: xuyen)?|nhieu|may))\b", phrase):
        bowel["bowel_frequency"] = "ít"
    elif re.search(rf"\b(?:khong|chua) (?:co )?{BOWEL_ACTION}(?: (?:lan nao|dau|roi|hom nay))*\s*$", phrase):
        bowel["bowel_frequency"] = "chưa đi"
    if bowel.get("bowel_form") and re.search(r"\bit (?:mac|uon di|muon di)(?: ngoai| cau)?\b", phrase):
        bowel["bowel_frequency"] = "ít"
    previous = conv["facts"].get("diarrhea", {})
    corrections = CORRECTION_CUE.search(phrase)
    recent = previous.get("state") == "present" and conv["turn_count"] - previous["turn"] <= 5
    literal = any("diarrhea" in understood.get(field, ()) for field in SHORT_ANSWERS)
    if allow_reference and recent and corrections and not literal:
        if bowel.get("bowel_form"):
            understood.setdefault("denied", []).append("diarrhea")
        elif bowel.get("bowel_frequency") == "chưa đi":
            understood.setdefault("unknown", []).append("diarrhea")
            bowel["retracted"] = "diarrhea"
    return bowel


def _merge_fever_levels(conv, updates, mentions, prior_fever, prior_high):
    """Update the severity of the same fever episode without inferring an unrelated absence."""
    facts = conv["facts"]
    fever = updates.get("fever")
    high = updates.get("high_fever")
    if not (fever or high):
        return
    fever_mention = mentions.get("fever", {})
    high_mention = mentions.get("high_fever", {})
    turn = conv["turn_count"]
    fever_is_later = (fever_mention.get("span") or (-1,))[0] > (high_mention.get("span") or (-1,))[0]
    fever_text = fever_mention.get("match_text", "") + " " + fever_mention.get("context", "")
    mild_level = bool(fever_mention.get("level_reduced")
                      or re.search(r"\b(?:sot (?:nhe|vua)|chi con sot|bot sot|do sot|giam sot|ha sot)\b", fever_text)
                      or (fever_mention.get("severity") == "low"))
    explicit_level_or_recurrence = mild_level or bool(re.search(r"\b(?:lai|tai phat|tro lai)\b", fever_text))
    linked = (prior_fever.get("implied_by") == "high_fever" or
              (not prior_fever.get("implied_by") and prior_fever.get("turn") == prior_high.get("turn")
               and prior_fever.get("turn") is not None
               and prior_fever.get("state") == prior_high.get("state") == "present"))

    if high == "present" and (not fever or fever == "absent" or not fever_is_later):
        facts["fever"] = {**facts["high_fever"], "implied_by": "high_fever"}
        conv["intensities"]["fever"] = conv["intensities"]["high_fever"]
    elif fever in {"absent", "resolved", "unknown"} and fever_mention.get("temporal") != "past" and (
            facts.get("high_fever", {}).get("state") == "present"):
        facts["high_fever"] = {**facts["fever"], "state": fever}
        conv["intensities"].pop("high_fever", None)
    elif not fever and linked and prior_fever.get("state") == "present" and high in {"resolved", "absent", "unknown"}:
        state = "resolved" if high == "resolved" else "unknown"
        facts["fever"] = {"state": state, "turn": turn, "implied_by": "high_fever"}
        if state == "resolved" and (ended_at := facts["high_fever"].get("ended_at")):
            facts["fever"]["ended_at"] = ended_at
        conv["intensities"].pop("fever", None)
    elif fever == "present" and not fever_mention.get("implied_by"):
        if high is not None or explicit_level_or_recurrence:
            facts["fever"].pop("implied_by", None)
        if high == "present" and fever_is_later:
            facts["high_fever"] = {"state": "resolved" if mild_level else "unknown", "turn": turn}
            conv["intensities"].pop("high_fever", None)
        elif not high and explicit_level_or_recurrence and prior_high.get("state") == "present":
            facts["high_fever"] = {"state": "resolved" if mild_level else "unknown", "turn": turn}
            conv["intensities"].pop("high_fever", None)


def _set_trend(fact, trend):
    """Mốc của diễn biến cũ không phải mốc cho diễn biến mới."""
    if fact.get("trend") != trend:
        fact.pop("trend_time", None)
        if "trend_time" in fact.get("slot_evidence", {}):
            fact["slot_evidence"] = {k: v for k, v in fact["slot_evidence"].items() if k != "trend_time"}
    fact["trend"] = trend


def merge_facts(conv, result):
    """Maintain one canonical state per concept; views are derived, never parallel."""
    states = [("present", "confirmed"), ("absent", "denied"), ("resolved", "resolved"), ("unknown", "unknown")]
    mentions = {m["code"]: m for m in result.get("mentions", ())}
    past_only = {m["code"] for m in mentions.values()
                 if m.get("temporal") == "past" and m["state"] == "unknown"}
    prior_fever = conv["facts"].get("fever", {})
    prior_high = conv["facts"].get("high_fever", {})
    updates = {}
    for state, key in states:
        for code in result.get(key, []):
            if state == "unknown" and code in past_only and code in conv["facts"]:
                continue
            previous = conv["facts"].get(code, {})
            item = dict(previous) if previous.get("state") == state == "present" else {}
            if state == "resolved" and previous.get("state") == "present":
                item = {key: previous[key] for key in (
                    "duration", "time_kind", "location", "episode_duration", "elapsed_duration", "circumstance", "frequency", "slot_evidence"
                ) if key in previous}
            item.update(state=state, turn=conv["turn_count"])
            if mention := mentions.get(code):
                item["temporal"] = mention["temporal"]
                if state == "present" and mention.get("severity") in {"low", "high"}:
                    item["severity"] = mention["severity"]
                if state == "present" and mention.get("duration"):
                    item["duration"] = mention["duration"]
                    if mention.get("time_kind"):
                        item["time_kind"] = mention["time_kind"]
                if state == "present" and mention.get("circumstance"):
                    item["circumstance"] = mention["circumstance"]
                if state == "present" and mention.get("frequency"):
                    item["frequency"] = mention["frequency"]
                if state == "present" and mention.get("trend"):
                    _set_trend(item, mention["trend"])
                if state == "present" and mention.get("quality"):
                    item["quality"] = mention["quality"]
                if state == "present" and "persistent_on_standing" in mention:
                    item["persistent_on_standing"] = mention["persistent_on_standing"]
                if state == "present" and mention.get("implied_by"):
                    item["implied_by"] = mention["implied_by"]
                if state == "resolved" and mention.get("ended_at"):
                    item["ended_at"] = mention["ended_at"]
            conv["facts"][code] = item
            updates[code] = state
            if state == "present":
                conv["intensities"][code] = result.get("intensities", {}).get(code, 1.0)
            else:
                conv["intensities"].pop(code, None)
    _merge_fever_levels(conv, updates, mentions, prior_fever, prior_high)
    for field, state in [("confirmed_symptoms", "present"), ("denied_symptoms", "absent"), ("resolved_symptoms", "resolved"), ("unknown_symptoms", "unknown")]:
        conv[field] = [code for code, fact in conv["facts"].items() if fact["state"] == state]


def visible_fact_items(conv):
    facts = conv["facts"]
    high_state = facts.get("high_fever", {}).get("state")
    return [(code, fact) for code, fact in facts.items() if code != "fever" or fact["state"] != high_state]


def unresolved_conflicts(text, understood):
    """Chỉ áp dụng tín hiệu đính chính cho dấu hiệu ngay sau nó."""
    states = {}
    mentions = sorted((m for m in understood.get("all_mentions", ()) if m.get("span")), key=lambda m: m["span"])
    end = 0
    previous_fever = None
    fever_conflict = False
    for item in mentions:
        start, stop = item["span"]
        if item["temporal"] == "current":
            values = states.setdefault(item["code"], set())
            if start >= end and CORRECTION_CUE.search(fold_assertions(text[end:start])):
                values.clear()
            values.add(item["state"])
            if item["code"] == "high_fever" or item["code"] == "fever" and item.get("severity") == "low":
                if previous_fever and item["code"] != previous_fever["code"] and (
                        item["state"] == previous_fever["state"] == "present"):
                    joiner = fold_assertions(text[previous_fever["span"][1]:start]).strip()
                    fever_conflict = bool(re.fullmatch(r"(?:va|hay|hoac)", joiner))
                else:
                    fever_conflict = False
                previous_fever = item
        end = max(end, stop)
    conflicts = {code for code, values in states.items() if {"present", "absent"} <= values}
    if fever_conflict:
        conflicts.add("high_fever")
    return conflicts


def progress_symptom(conv, text):
    """Find a recent self symptom for a progress report independent of the question."""
    active = conv["confirmed_symptoms"]
    if len(active) != 1 or conv.get("focus") == "mental_health":
        return None
    code = active[0]
    fact = conv["facts"][code]
    reference_turn = max(fact["turn"], conv.get("symptom_resume_turn", -1))
    if (conv["turn_count"] - reference_turn > 5
            or conv.get("last_other_report", -1) > fact["turn"]):
        return None
    if (pause := conv.get("pending_paused")):
        marked_self = re.match(r"^(?:toi|tui|minh|em) ", dialogue_phrase(text))
        continued = conv.get("last_dialogue_move") == "progress" and fact["turn"] == conv["turn_count"] - 1
        if pause != "information" or not (marked_self or continued):
            return None
    return code


def record_progress(conv, text):
    """Update a clear self-reference without treating improvement as resolution."""
    if not (code := progress_symptom(conv, text)):
        return None
    fact = conv["facts"][code]
    phrase = dialogue_phrase(text)
    if re.search(r"\bhoi hoi\b", phrase):
        fact["severity"] = "low"
        wording = "đang ở mức nhẹ"
    elif dialogue_move(text) == "unchanged":
        _set_trend(fact, "unchanged")
        wording = "vẫn như trước"
    else:
        worsened = re.search(r"\b(?:nang|te hon|kho chiu hon)\b", phrase)
        _set_trend(fact, "worse" if worsened else "improving")
        wording = "nặng hơn" if worsened else "đã đỡ hơn"
    fact["turn"] = conv["turn_count"]
    return code, wording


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
