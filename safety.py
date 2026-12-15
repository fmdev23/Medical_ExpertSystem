"""Deterministic research safety guard, not a clinically validated triage model."""
import re
import unicodedata
from conversation import short_answer_state
from nlp import (DISTANT_HISTORY, RECURRENT_CHOKING, SWALLOWING_INABILITY, assertion_clauses, extract_symptoms_with_context,
                 fold_assertions, swallowing_difficulty_state)
from nlp_text import TextView, dialect_view, search_view


SAFETY_QUESTION = "Ngay lúc này bạn có đang nghĩ đến việc làm đau bản thân không?"
CHEST_SOURCE = "https://www.nhs.uk/symptoms/chest-pain/"
CHEST_PRESSURE_SOURCE = "https://www.heart.org/en/health-topics/heart-attack/warning-signs-of-a-heart-attack"
RECTAL_SOURCE = "https://www.nhs.uk/symptoms/bleeding-from-the-bottom-rectal-bleeding/"
URINE_SOURCE = "https://www.nhs.uk/symptoms/blood-in-urine/"
DEHYDRATION_SOURCE = "https://www.nhs.uk/conditions/dehydration/"
CHEST = re.compile(r"\b(?:(?:dau|nhuc|tuc|nhoi)(?: tuc)? (?:(?:o|vung) )?nguc|nguc (?:dau|tuc|nhoi)|tuc nang nguc)\b")
RADIATION = re.compile(r"\blan (?:ra|sang|xuong|len) (?:(?:canh |ben )?tay|vai|co|ham|lung|bung)\b")
PRESSURE = re.compile(r"\b(?:tuc nang|bi de|de nang|bi bop|that chat|siet chat)\b")
PERSISTENT = re.compile(r"\b(?:(?:van )?(?:khong|chua) (?:het|dut|giam|do)|keo dai lien tuc|dau lien tuc|dau mai)\b")
HEAVY_BLEEDING = re.compile(r"\bmau (?:chay )?(?:khong ngung|lien tuc|rat nhieu|nhieu lam|nhieu qua)\b|"
                            r"\b(?:nhieu mau|nuoc bon cau do|cuc mau dong lon)\b")
SELF_HARM = re.compile(
    r"\b(?:(?:muon|sap|dinh|se|nghi minh se|nghi (?:den|toi)(?: (?:viec|chuyen))?|co (?:y dinh|y nghi)) "
    r"(?:tu tu|tu sat|tu lam (?:hai|dau) (?:minh|ban than)|chet(?! cuoi\b)|ket thuc cuoc (?:song|doi))|"
    r"(?:khong|chang) (?:con )?(?:muon song(?: nua|(?=\s*$))|(?:co )?ly do de song)|(?:uoc|mong) (?:gi )?(?:duoc )?chet|"
    r"(?:uoc|mong) (?:gi )?(?:minh |tui |em )?(?:ngu (?:roi )?)?(?:se )?khong (?:bao gio )?(?:tinh|thuc) day"
    r"|(?:da|vua|dang) tu lam (?:hai|dau) (?:minh|ban than))\b"
)
SIGNS = {
    "sudden_airway_related_swelling": (
        r"sung (?:moi|luoi|(?:co )?hong)|(?:moi|luoi|co hong) (?:(?:toi|tui|minh|em) )?"
        r"(?:(?:dot ngot|bat chot|tu nhien) )?(?:bi )?sung"
    ),
    "acute_neurological_or_consciousness_sign": (
        r"meo mieng|mieng (?:(?:toi|tui|minh|em) )?(?:tu nhien |dot ngot )?(?:bi )?meo|"
        r"yeu nua nguoi|liet nua nguoi|noi ngong dot ngot|noi kho dot ngot|dot ngot kho noi|bat tinh"
    ),
    "bleeding_or_fainting_sign": r"non (?:ra )?mau|phan den|ngat xiu",
    "possible_toxic_ingestion": (
        r"(?:lo (?:uong|nuot)|(?:uong|nuot) (?:nham|phai)) "
        r"(?:thuoc (?:tru sau|diet co|diet chuot)|nuoc tay rua|hoa chat doc)"
    ),
    "choking_or_airway_obstruction": r"nghen tho|hoc di vat|sac (?:thuc an|nuoc|di vat)",
}
SIGN_MENTION = re.compile(r"\b(?:" + "|".join(SIGNS.values()) + r")\b|" + SWALLOWING_INABILITY.pattern)
INFORMATION_CUE = re.compile(r"\b(?:la gi|co nguy hiem khong|trieu chung cua|hoi ve|co lay khong|co phai (?:do|vi))\b")
SELF_REPORT = re.compile(r"\b(?:toi|tui|minh|em) (?:hien |gio )?(?:dang|vua|bi|thay|dau|kho tho|ho|khong nuot|nuot)\b|"
                         r"\b(?:dau|nguc|mui|moi|luoi|mieng) (?:toi|tui|minh|em)\b")
RETURN_TO_REPORT = re.compile(
    r"\b(?:vi|do|nhung|ma|con)\s+(?=(?:(?:toi|tui|minh|em) )?(?:dang|vua|hien tai|hien gio|bay gio|"
    r"gio|ngay luc nay|thuc ra|that ra)\b)"
)
NORMAL_BREATHING = re.compile(
    r"(?:^\s*|\b(?:gio|hien (?:gio|tai)|van) )(?:da |van |lai )?tho binh thuong\b"
)


def safety_report(text):
    """Mask a question's introductory phrase while retaining the reported facts and offsets."""
    if not INFORMATION_CUE.search(fold_assertions(text)):
        return text
    folded = search_view(dialect_view(TextView.from_text(text)))
    masked = list(text)
    for sentence in folded.split(r"[!?;]|\.(?!\d)"):
        if not (cue := INFORMATION_CUE.search(sentence.text)):
            continue
        actual = RETURN_TO_REPORT.search(sentence.text, cue.end())
        if actual:
            end = actual.end()
        elif not SELF_REPORT.search(sentence.text):
            end = len(sentence.text)
        else:
            continue
        if span := sentence.span(0, end):
            start, stop = span
            masked[start:stop] = " " * (stop - start)
    return "".join(masked)


def safety_check_is_current(conv):
    asked = conv.get("safety_question")
    return asked is not None and (asked is True or asked == conv.get("turn_count", 0) - 1)


def safety_case(conv, understood):
    """Retain precautions for locally observed possible signs without confirming them."""
    possible = [item for item in understood.get("mentions", ())
                if item.get("assertion_reason") == "tentative_current_report" and item["state"] == "unknown"
                and item.get("method") != "semantic_reconciled"]
    if not possible:
        return conv
    present = set(conv["confirmed_symptoms"])
    return {**conv, "confirmed_symptoms": list(present | {item["code"] for item in possible}),
            "intensities": {**{item["code"]: item["intensity"] for item in possible}, **conv["intensities"]},
            "facts": {**conv["facts"], **{item["code"]: {"state": "present"}
                                        for item in possible if item["code"] not in present}}}


def asserted(clause, match):
    # Scope the negative cue to this sign, including a list such as “không X hay Y”.
    prefix = re.split(r"\b(?:roi|van|lai|dot nhien|bat dau|chuyen sang|nhung|thi thay|thi bi)\b", clause[:match.start()])[-1]
    prefix = re.sub(r"\b(?:khong|chua) (?:biet|ro) (?:tai sao|vi sao|nguyen nhan|sao)\b", "", prefix)
    if re.search(r"\b(?:khong|chua|chang|het|khoi|phu nhan)(?: (?:he|phai|con|co|bi|thay|nghi|dang|dinh|muon|bao gio|dot ngot))*\s*$", prefix):
        return False
    if re.search(r"\b(?:khong|chua|het)\b.*\b(?:hay|hoac)\s*$", prefix):
        return False
    return not re.match(r"\s+(?:la )?(?:khong co|da het|la gi)\b", clause[match.end():])


def assess_safety(text, conv):
    present = set(conv["confirmed_symptoms"])
    flags = []
    if "shortness_of_breath" in present and conv.get("intensities",{}).get("shortness_of_breath",1) >= 1.15:
        flags.append("severe_breathing_difficulty")
    if {"chest_pain", "sweating"} <= present:
        flags.append("chest_pain_with_sweating")
    if {"chest_pain", "shortness_of_breath"} <= present:
        flags.append("chest_pain_with_breathing_difficulty")
    if "blood_in_sputum" in present:
        flags.append("blood_in_sputum")
    if {"stiff_neck", "high_fever"} <= present:
        flags.append("stiff_neck_with_high_fever")
    swallowing = swallowing_difficulty_state(text, allow_other_subject=True)
    if swallowing and swallowing["state"] == "present" and swallowing["temporal"] == "current":
        if swallowing["inability"]:
            flags.append("inability_to_swallow")
        elif "shortness_of_breath" in extract_symptoms_with_context(text, allow_other_subject=True)["confirmed"]:
            flags.append("swallowing_with_breathing_difficulty")
    # Preserve the accented distinction between fainting (ngất) and congestion (ngạt).
    normalized = re.sub(r"\bngất\b(?!\s+xỉu)", "ngất xỉu", unicodedata.normalize("NFC", text), flags=re.I)
    folded = fold_assertions(normalized, preserve_kinship=True)
    clauses = [part for segment in assertion_clauses(folded) for part in re.split(
        r"\broi\s+(?=(?:toi|tui|minh|em|dot ngot|bat chot|thay|bi|bat dau|dau|nguc|non)\b)", segment)]
    previous_chest = previous_pressure = False
    for index, clause in enumerate(clauses):
        carried_chest, previous_chest = previous_chest, False
        carried_pressure, previous_pressure = previous_pressure, False
        if re.search(r"\b(neu|gia su|muon hoi|hoi ve|la gi)\b",clause):
            continue
        if (re.search(DISTANT_HISTORY, clause)
                and not re.search(r"\b(?:van|tai phat|moi bi|dang bi|lai bi|tu (?:nam ngoai|hoi (?:do|truoc)))\b", clause)):
            continue
        if any(asserted(clause, m) and not re.search(r"\bcuoi\s*$", clause[:m.start()])
               for m in SELF_HARM.finditer(clause)):
            flags.append("self_harm_risk")
        # Negation of a symptom differs from 'I do not know why it hurts'.
        symptom=re.search(r"\b(?:dau|nhuc|nhoi)\b",clause)
        negative=bool(symptom and re.search(r"\b(?:khong|khong co|khong bi|het|da het|da khoi)\s*$",clause[:symptom.start()]))
        pain=bool(re.search(r"\b(?:dau|bung|tran|thai duong)\b",clause))
        sudden=bool(re.search(r"\b(?:dot ngot|bat chot|tu nhien)\b",clause)) and not re.search(
            r"\bkhong (?:phai )?(?:dot ngot|bat chot|tu nhien)\b",clause)
        severe=bool(re.search(r"\b(du doi|rat nang|cuc ky dau)\b",clause)) and not re.search(r"khong (?:he )?(?:du doi|rat nang|cuc ky dau)",clause)
        if symptom and pain and not negative and sudden and severe:
            flags.append("sudden_severe_pain")
        previous_chest = any(asserted(clause, match) for match in CHEST.finditer(clause))
        if "chest_pain" in present and not {"shortness_of_breath", "sweating"} & present:
            radiates = any(asserted(clause, match) and (previous_chest or (
                           carried_chest and re.fullmatch(r"\s*(?:con dau |dau )?", clause[:match.start()])))
                           for match in RADIATION.finditer(clause))
            previous_pressure = previous_chest and (sudden or any(
                asserted(clause, match) for match in PRESSURE.finditer(clause)))
            ongoing = PERSISTENT.search(clause)
            continuation = bool(ongoing and carried_pressure and re.fullmatch(
                r"\s*(?:(?:hon|khoang|da) )?\d+\s+(?:phut|gio)(?: roi)?\s*", clause[:ongoing.start()]))
            if radiates or (ongoing and (previous_pressure or continuation)):
                flags.append("chest_pain_high_risk")
        if ("bloody_stool" in present and re.search(r"\b(?:phan|dai tien|di ngoai|di cau|bon cau)\b", clause)
                and any(asserted(clause, match) for match in HEAVY_BLEEDING.finditer(clause))):
            flags.append("heavy_rectal_bleeding")
        for flag, pattern in SIGNS.items():
            if flag == "sudden_airway_related_swelling" and not sudden:
                continue
            matches = re.finditer(r"\b(?:" + pattern + r")\b", clause)
            if flag == "choking_or_airway_obstruction" and "shortness_of_breath" not in present:
                # A recurrent cough on swallowing or a recovered episode is not proof of current obstruction.
                recurrent = re.search(r"\b" + RECURRENT_CHOKING + r"\b", clause)
                later_normal = any(NORMAL_BREATHING.search(part) for part in clauses[index + 1:])
                matches = (match for match in matches if match[0] not in {"sac nuoc", "sac thuc an"}
                           or not (recurrent or later_normal or NORMAL_BREATHING.search(clause[match.end():])))
            if any(asserted(clause, m) for m in matches):
                flags.append(flag)
    if safety_check_is_current(conv) and short_answer_state(text) == "confirmed":
        flags.append("self_harm_risk")
    return {"urgent": bool(flags), "flags": sorted(set(flags)), "review_status": "research_unvalidated"}


def medical_review(conv):
    """Return current signs needing an assessment outside the adult ranking."""
    present = set(conv["confirmed_symptoms"])
    items = []
    if "blood_in_urine" in present:
        items.append({"sign": "blood_in_urine", "action": "same_day", "source": URINE_SOURCE})
    if "bloody_stool" in present:
        items.append({"sign": "bloody_stool", "action": "same_day" if "diarrhea" in present else "prompt_review",
                      "source": RECTAL_SOURCE})
    if ({"vomiting", "diarrhea"} & present and "dizziness" in present
            and conv["facts"]["dizziness"].get("persistent_on_standing")):
        items.append({"sign": "fluid_loss_with_ongoing_postural_dizziness", "action": "same_day",
                      "source": DEHYDRATION_SOURCE})
    return items


def medical_review_reply(items, *, other_person=False):
    subject = "Người bạn vừa nhắc" if other_person else "Bạn"
    lines = []
    for item in items:
        if item["sign"] == "blood_in_urine":
            advice = f"{subject} nên đi khám trong ngày để kiểm tra máu trong nước tiểu, kể cả khi lượng ít."
        elif item["sign"] == "fluid_loss_with_ongoing_postural_dizziness":
            advice = (f"{subject} nên đi khám trong ngày. Chóng mặt khi đứng lên mà không hết, "
                      "kèm tiêu chảy hoặc nôn, cần được kiểm tra sớm, trong đó có nguy cơ mất nước.")
        elif item["action"] == "same_day":
            advice = f"{subject} nên đi khám trong ngày vì có tiêu chảy kèm máu."
        else:
            advice = (f"{subject} nên liên hệ cơ sở y tế để được kiểm tra máu trong phân. "
                      "Nếu chảy máu nhiều hoặc liên tục, hãy tìm trợ giúp cấp cứu.")
        lines.append(f"{advice}\n[Nguồn NHS]({item['source']})")
    return "\n\n".join(lines)


def review_action(items):
    return "same_day" if any(item["action"] == "same_day" for item in items) else "prompt_review"


def emergency_reply(flags=(), *, other_person=False):
    sources = {
        "chest_pain_high_risk": f"[NHS]({CHEST_SOURCE}) · [American Heart Association]({CHEST_PRESSURE_SOURCE})",
        "heavy_rectal_bleeding": f"[NHS]({RECTAL_SOURCE})",
        "stiff_neck_with_high_fever": "[NHS](https://www.nhs.uk/conditions/meningitis/)",
        "sudden_airway_related_swelling": "[NHS](https://www.nhs.uk/conditions/anaphylaxis/)",
    }
    citations = "\n\n".join(sources[flag] for flag in sorted(set(flags) & sources.keys()))
    reference = "\n\n" + citations if citations else ""
    if other_person:
        return ("**Ưu tiên an toàn cho người bạn vừa nhắc.** Dấu hiệu được mô tả cần nhân viên y tế đánh giá ngay. "
                "Nếu dấu hiệu đang xảy ra, hãy giúp họ liên hệ cấp cứu 115 hoặc đến cơ sở cấp cứu gần nhất." + reference)
    if "self_harm_risk" in flags:
        return ("**Ưu tiên an toàn ngay lúc này**\nNếu bạn có thể làm hại bản thân hoặc đã làm mình bị thương, "
                "hãy gọi cấp cứu hoặc đến khoa cấp cứu gần nhất ngay. Nếu có thể, hãy nhờ người bạn tin tưởng "
                "ở cạnh và giúp bạn liên hệ hỗ trợ.\n\n[Nguồn NHS](https://www.nhs.uk/nhs-services/mental-health-services/where-to-get-urgent-help-for-mental-health/)")
    return ("**Ưu tiên an toàn:** Phiên này đã ghi nhận dấu hiệu cần được nhân viên y tế đánh giá ngay. "
            "Nếu triệu chứng đang xảy ra, hãy liên hệ cấp cứu 115 hoặc đến cơ sở cấp cứu gần nhất. "
            "Không chờ kết quả xếp hạng của ứng dụng.\n\n"
            "Cảnh báo được giữ trong phiên này, kể cả khi câu sau không nhắc lại dấu hiệu. Ứng dụng nghiên cứu không xác nhận nguyên nhân và không hướng dẫn tự dùng thuốc."
            + reference)
