"""Deterministic research safety guard, not a clinically validated triage model."""
import re
from nlp import assertion_clauses, fold_assertions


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
    folded = fold_assertions(text)
    for clause in assertion_clauses(folded):
        if re.search(r"\b(neu|gia su|muon hoi|hoi ve|la gi)\b",clause):
            continue
        if re.match(r"\s*(?:(?:toi|tui|minh|em) )?(?:dang )?(?:"
                    r"(?:muon|sap|dinh|se|nghi minh se|nghi (?:den|toi)(?: viec)?|co y dinh) "
                    r"(?:tu tu|tu sat|tu lam hai minh|tu lam dau minh|chet(?! cuoi\b)|ket thuc cuoc song)|"
                    r"khong (?:con )?muon song nua)\b", clause):
            flags.append("self_harm_risk")
        # Negation of a symptom differs from 'I do not know why it hurts'.
        symptom=re.search(r"\b(?:dau|nhuc|nhoi)\b",clause)
        negative=bool(symptom and re.search(r"\b(?:khong|khong co|khong bi|het|da het|da khoi)\s*$",clause[:symptom.start()]))
        pain=bool(re.search(r"\b(?:dau|bung|tran|thai duong)\b",clause))
        sudden=bool(re.search(r"dot ngot|bat chot",clause)) and not re.search(r"khong (?:phai )?(?:dot ngot|bat chot)",clause)
        severe=bool(re.search(r"\b(du doi|rat nang|cuc ky dau)\b",clause)) and not re.search(r"khong (?:he )?(?:du doi|rat nang|cuc ky dau)",clause)
        if symptom and pain and not negative and sudden and severe:
            flags.append("sudden_severe_pain")
        if re.search(r"\b(khong|het|da khoi)\b",clause) and not re.search(r"khong (?:biet|ro) (?:tai sao|vi sao|nguyen nhan|sao)",clause):
            continue
        if re.search(r"\bsung (?:moi|luoi|(?:co )?hong)\b",clause) and "dot ngot" in clause:
            flags.append("sudden_airway_related_swelling")
        if re.search(r"\b(meo mieng|yeu nua nguoi|liet nua nguoi|noi ngong dot ngot|noi kho dot ngot|dot ngot kho noi|bat tinh)\b", clause):
            flags.append("acute_neurological_or_consciousness_sign")
        if re.search(r"\b(?:non (?:ra )?mau|phan den|ngat xiu)\b",clause):
            flags.append("bleeding_or_fainting_sign")
    return {"urgent": bool(flags), "flags": sorted(set(flags)), "review_status": "research_unvalidated"}


def emergency_reply(flags=(), *, other_person=False):
    if other_person:
        return ("**Ưu tiên an toàn cho người bạn vừa nhắc.** Dấu hiệu được mô tả cần nhân viên y tế đánh giá ngay. "
                "Nếu dấu hiệu đang xảy ra, hãy giúp họ liên hệ cấp cứu 115 hoặc đến cơ sở cấp cứu gần nhất.")
    if "self_harm_risk" in flags:
        return ("**Ưu tiên an toàn ngay lúc này**\nNếu bạn có thể làm hại bản thân hoặc đã làm mình bị thương, "
                "hãy gọi cấp cứu hoặc đến khoa cấp cứu gần nhất ngay. Nếu có thể, hãy nhờ người bạn tin tưởng "
                "ở cạnh và giúp bạn liên hệ hỗ trợ.\n\n[Nguồn NHS](https://www.nhs.uk/nhs-services/mental-health-services/where-to-get-urgent-help-for-mental-health/)")
    return ("**Ưu tiên an toàn:** Phiên này đã ghi nhận dấu hiệu cần được nhân viên y tế đánh giá ngay. "
            "Nếu triệu chứng đang xảy ra, hãy liên hệ cấp cứu 115 hoặc đến cơ sở cấp cứu gần nhất. "
            "Không chờ kết quả xếp hạng của ứng dụng.\n\n"
            "Cảnh báo được giữ trong phiên này, kể cả khi câu sau không nhắc lại dấu hiệu. Ứng dụng nghiên cứu không xác nhận nguyên nhân và không hướng dẫn tự dùng thuốc.")
