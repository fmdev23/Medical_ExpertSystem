"""Offline routing of a turn. Classification never writes to the clinical record."""
import re
import unicodedata

from chatbot import (CIRCUMSTANCE, FIELDS, IMPACT_STATEMENT, INFORMATIONAL_INTENTS, MENTAL_CONTEXT_SIGNS, chat_intent, detail_duration, duration_answer, episode_answer,
                     mentioned_topics, mental_health_concern, onset_target, recent_onset)
from conversation import dialogue_phrase
from medical_entities import find_entities
from nlp import (DIFFICULTY_SWALLOWING, SWALLOWING_DIFFICULTY, extract_symptoms_with_context, factual_text, fold_assertions, is_record_instruction,
                 measured_temperature, swallowing_difficulty_state, symptom_language_candidates, visible_symptom_codes)
from safety import SAFETY_QUESTION, SIGN_MENTION
from symptom_ranking import clarification_candidate


def emotion_kind(phrase):
    if re.search(r"\b(?:tuyet vong|be tac|khong con (?:hy vong|loi thoat)|"
                 r"(?:cam |cang |thay )?chiu (?:het|khong) noi\b.*\bkhong con loi ra)\b", phrase):
        return "distress"
    if re.search(r"\b(?:co don|lac long|tam su|(?:chang|khong) biet (?:noi|ke)(?: chuyen)? (?:voi|cho) ai|"
                 r"kho (?:noi|ke|mo long) (?:chuyen )?(?:voi|cho) ai|"
                 r"(?:chang|khong) (?:co )?ai (?:ngoi |chiu |muon )?(?:nghe|noi|de ke))\b", phrase):
        return "lonely"
    if (re.search(r"\b(?:buon(?! (?:non|oi|ngu|tieu|di ngoai|di cau|cuoi))|chan qua|chan nan|ap luc|stress|"
                  r"so qua|lo qua|nang long|met (?:trong )?long|long (?:thay )?nang (?:qua|triu))\b", phrase)
            or re.search(r"\b(?:toi|tui|minh|em) (?:dang |thay |lai )?(?:rau|lo (?:vi|chuyen|vu|lam|cho))\b", phrase)
            or re.search(r"\b(?:hoi |rat |dang )lo(?: lang)?(?=\s*(?:[,;.!?]|$)| (?:khong|chua) biet\b)", phrase)
            or mental_health_concern(phrase)):
        return "feelings"
    return None


def separate_information(text):
    """Mask standalone knowledge questions so nearby reports keep their original spans."""
    inquiries = [segment for segment in re.finditer(r"[^.!?;]+[.!?;]?", text)
                 if chat_intent(segment[0].strip()) == "information"]
    if not inquiries:
        return text, None
    report = list(text)
    for segment in inquiries:
        report[segment.start():segment.end()] = " " * len(segment[0])
    report = "".join(report)
    return (report, inquiries[0][0].strip()) if report.strip(" .!?;,") else (text, None)


def route_turn(text, conv, understood, detail, move, changes, *, general_question=False, affect=()):
    phrase = dialogue_phrase(text)
    pending = conv.get("pending_question") or {}
    codes = {code for field in FIELDS.values() for code in understood.get(field, ())}
    feeling = emotion_kind(phrase) or any(item["state"] == "present" and item["temporal"] == "current" for item in affect)
    measured = measured_temperature(factual_text(text))
    bodily_frame = (re.search(r"\b(?:trong nguoi|met ra roi|met la|kiet suc)\b", phrase)
                    or "cơ thể" in unicodedata.normalize("NFC", text.lower()))
    explicit_fatigue = any(m["code"] == "fatigue" and m.get("match_text") not in {None, "met"}
                           for m in understood.get("mentions", ()))
    physical_fatigue = "fatigue" in codes and (bodily_frame or (explicit_fatigue and conv.get("focus") != "mental_health"))
    sleep_report = "restlessness" in codes and re.search(
        r"\b(?:ngu khong duoc|khong ngu duoc|kho ngu|tran troc)\b", phrase)
    # “Trằn trọc” khi tâm sự có thể chỉ nỗi lo, còn khó ngủ là lời kể trực tiếp.
    explicit_sleep = (sleep_report and (detail == "assessment" or feeling or conv.get("focus") != "mental_health"
                                       or (codes == {"restlessness"} and
                                           re.search(r"\b(?:kho ngu|ngu khong duoc|khong ngu duoc)\b", phrase)))
                      or "restlessness" in codes and re.search(r"\b(?:ngu khong ngon|vao (?:duoc )?giac|chop mat)\b", phrase))
    if (conv.get("confirmed_symptoms") and "fatigue" in codes
            and re.search(r"\b(?:van con met|met du lam)\b", phrase) and not feeling):
        physical_fatigue = True
    has_physical = bool(codes - MENTAL_CONTEXT_SIGNS or physical_fatigue or explicit_sleep or measured is not None)
    if not (has_physical or changes or feeling) and is_record_instruction(text):
        return "off_topic", "record_instruction"
    age = understood.get("age_update", {})
    # Số viên là một chủ đề riêng. Không dùng số lượng để suy ra tuổi hay độc tính.
    if not (codes or changes or age) and re.fullmatch(
            r"(?:(?:hoi )?(?:sang|trua|chieu|toi)(?: nay| qua)?[, ]+)?"
            r"(?:(?:toi|tui|minh|em) )?(?:(?:da|vua|moi|lo|co) )?(?:uong|nuot) "
            r"(?:khoang )?(?:\d+|mot|hai|ba|bon|nam) vien(?: thuoc)?(?: roi| hoi sang| toi qua| sang nay)?", phrase):
        return "unknown", "medication_quantity"
    if not (codes or changes) and re.search(r"\b(?:khong|chua) (?:nho|biet|ro) (?:ten |loai )?thuoc\b", phrase):
        return "unknown", "unknown_medicine"
    if not (codes or changes or age or general_question or text.rstrip().endswith("?")):
        if (len(conv["confirmed_symptoms"]) >= 2 and re.search(
                r"\b(?:xuat hien|bat dau|khoi phat) (?:khong cung (?:luc|thoi diem)|"
                r"(?:o |vao )?(?:hai )?thoi diem khac nhau|cach nhau)\b", phrase)):
            return "unknown", "separate_onsets"
        if re.fullmatch(r"(?:(?:toi|tui|minh|em) )?\d{1,3} tuoi (?:cach day .+|hoi (?:nam|thang|tuan) .+)", phrase):
            return "unknown", "past_age"
    if (pending.get("field") == "age" and not conv.get("pending_paused") and not (age or codes or changes)
            and (move in {"acknowledgement", "vague"} or re.fullmatch(
                r"(?:khong phai vay|(?:(?:chac|hinh nhu) )?(?:(?:toi|tui|minh|em) )?"
                r"(?:(?:tu|khoang|tam|chac) )?\d+(?:\s*(?:den|toi|[-–])\s*\d+)?"
                r"(?: tuoi)?(?: roi| gi do)?)", phrase))):
        return "unknown", "age_clarification"
    if age and not has_physical and not changes:
        if "age_unavailable" in age:
            return "clarification", "age_preference"
        return ("clarification" if pending.get("field") == "age" or conv["facts"] else "medical_symptom"), "symptoms"
    if (pending and not has_physical and re.fullmatch(
            r"(?:thoi )?(?:bo qua|bo|cho qua) (?:cau hoi(?: nay| do)?|cau (?:nay|do))(?: di)?|"
            r"(?:(?:toi|tui|minh|em) )?khong muon tra loi(?: cau (?:nay|do))?(?: dau)?", phrase)):
        return "clarification", "skip_question"
    resume = re.fullmatch(r"(?:(?:thoi|toi|tui|minh|em)[, ]+)?(?:quay lai|tro lai|noi tiep) (?:vu |chuyen |cau hoi )?"
                          r"(?:ve )?([^,;.!?]{1,45})", phrase)
    if resume and (conv["facts"] or pending) and not re.search(r"\b(?:tui|toi|minh|van|dang|moi|lai bi|bi them)\b",
                                                               re.sub(r" cua (?:toi|tui|minh|em)$", "", resume[1])):
        if not has_physical and (emotion_kind(resume[1]) or re.search(r"\b(?:cam xuc|tam trang|tinh than)\b", resume[1])):
            return "emotional_support", "resume_emotional"
        return "clarification", "resume"
    if detail == "context_reason" and conv["facts"]:
        return "health_information", detail
    aside = re.search(r"\b(?:ngoai le|lap trinh|python|viet code|doan code|choi game|gia vang|gia co phieu|"
                      r"thoi tiet|da banh|bong da|doi bong|giai toan|xem phim)\b", phrase)
    weather = re.search(r"\b(?:troi|ngoai (?:kia|troi|duong)) (?:co |dang |sap |con |se |van )?"
                        r"(?:mua|nang|nong|lanh|co gio|ram|nhieu may)\b", phrase)
    if not weather and re.match(r"^troi (?:o|tren|tai) .{1,45} (?:co|sap|se) mua (?:khong|hong)\b", phrase):
        weather = True
    if (aside or weather) and not (has_physical or changes):
        return "off_topic", "off_topic"
    if not (has_physical or changes) and any(
            item["temporal"] == "current" and item["state"] == "resolved" for item in affect):
        return "emotional_support", "mental_health"
    if not (has_physical or changes or feeling) and re.fullmatch(
            r"(?:(?:khong|hong) co gi(?: dau)?[, ]+)?(?:(?:tui|toi|minh|em) )?(?:chi )?hoi choi(?: thoi| do)?",
            phrase):
        return "casual", "pause"
    if re.search(r"\b(?:bo qua|doi chu de|chuyen chu de|(?:khong|hong) muon (?:noi|ke|tra loi)|chua muon ke)\b", phrase) and not has_physical:
        return "casual", "pause"
    if not has_physical and not changes:
        if re.fullmatch(r"(?:cho (?:toi|tui|minh|em) )?hoi (?:them|chut|mot cau) (?:duoc|dang)(?: (?:khong|hong))?", phrase):
            return "casual", "ask_permission"
        if re.fullmatch(r"(?:da[, ]+)?(?:(?:xin |tam biet |xin tam biet )?chao(?: (?:tam biet|ban|nha|nhe|buoi sang))?"
                        r"(?: nghen)?(?:[, ]+(?:(?:ban )?dang lam gi(?: vay)?|"
                        r"(?:(?:toi|tui|minh|em) )?(?:muon )?hoi (?:chut|ti|mot (?:chut|cau))"
                        r"(?: (?:duoc|dang)(?: (?:khong|hong))?)?))?|"
                        r"tam biet(?: ban)?|(?:hi|hello|hey)(?: ban)?|start|(?:hom nay |bua nay |nay )?ban (?:co )?khoe (?:khong|hong))", phrase):
            return "casual", "farewell" if "biet" in phrase else "greeting"
        if re.search(r"\b(?:tam chuyen|tro chuyen|vui (?:lam|qua|ghe)|cuoi (?:muon )?chet|chet cuoi)\b", phrase):
            return "casual", "chat"
    if detail in {"thanks", "about"} or re.fullmatch(r"(?:da[, ]+)?cam on(?: ban)?(?: nhieu| lam)?", phrase):
        return "casual", "about" if detail == "about" else "thanks"
    if detail in INFORMATIONAL_INTENTS and detail != "information":
        return "health_information", detail
    if detail == "assessment" and not (has_physical or changes):
        return "health_information", detail
    if detail == "context_assessment" and not (has_physical or changes):
        return ("health_information", "assessment") if conv["facts"] else ("unknown", detail)
    factual = dialogue_phrase(factual_text(text))
    if (detail == "information" and understood.get("unparsed_complaint")
            and re.search(r"\b(?:bung|nguc|hong|dau|lung)\b.+\b(?:(?:khong|chua|chang) (?:ro|biet|chac)|kho ta)\b", factual)
            and not re.search(r"\b(?:muon hoi|hoi ve|trieu chung cua)\b", factual)):
        return "medical_symptom", "symptoms"
    hypothetical = not factual or bool(re.fullmatch(r"(?:(?:toi|tui|minh|em) )?chi hoi(?: (?:thoi|de biet))?[, ]*", factual))
    if re.match(r"(?:neu|gia su|vi du|chang han)\b", phrase) and measured is None:
        if re.search(r"\b(?:do|nhiet do|than nhiet)\b.*\d", phrase) and not has_physical:
            return "health_information", "hypothetical_measurement"
    if detail == "information" or general_question:
        # A term inside a definition question is evidence of topic, never a patient fact.
        topic = re.split(r"\b(?:là gì|la gi)\b", text, flags=re.I)[0]
        if (mentioned_topics(text) or find_entities(topic) or extract_symptoms_with_context(topic).get("mentions") or
                SWALLOWING_DIFFICULTY.search(fold_assertions(topic)) or
                SIGN_MENTION.search(phrase)
                or re.search(r"\b(?:suc khoe|benh|thuoc|trieu chung|xet nghiem)\b", phrase)):
            return "health_information", "information"
    if hypothetical:
        return "health_information", "information"
    if not (has_physical or changes or feeling) and re.fullmatch(
            r"(?:(?:gan day|dao nay|may (?:bua|hom|ngay) nay) )?"
            r"(?:(?:toi|tui|minh|em) )?an(?: (?:vao|vo))? (?:khong|hong) (?:con )?(?:thay )?ngon",
            phrase):
        return "unknown", "appetite_question"
    if not (has_physical or changes or feeling) and re.fullmatch(
            r"(?:(?:hom nay|bua nay|nay|may nay|sang nay|gio) )?(?:(?:toi|tui|minh|em) )?"
            r"(?:(?:thay|cam thay) )?(?:(?:(?:trong )?(?:nguoi|long) )?(?:khong|hong|chua) (?:duoc )?(?:khoe|on)"
            r"(?: (?:lam|may|chut nao|nom na))?|(?:trong )?nguoi (?:ky ky|la la|khang khac))", phrase):
        return "unknown", "wellbeing_question"
    if not (codes or changes or feeling) and re.fullmatch(
            r"(?:(?:toi|tui|minh|em) )?trong (?:minh|nguoi) kho chiu(?: du| qua| lam)*", phrase):
        return "unknown", "wellbeing_question"
    if not (codes or changes or text.rstrip().endswith("?")) and re.fullmatch(
            r"(?:(?:bay gio|gio|hien (?:tai|gio)|nay) )?(?:(?:toi|tui|minh|em) )?"
            r"(?:(?:da|lai|van) )?nuot (?:binh thuong|duoc(?: nuoc (?:bot|mieng))?)"
            r"(?: tro lai| nhu truoc)?(?: roi)?", phrase):
        return "medical_symptom", "swallowing_able"
    swallowing = swallowing_difficulty_state(text)
    if swallowing:
        if codes == {DIFFICULTY_SWALLOWING} and not changes:
            observation = next(item for item in understood["mentions"] if item["code"] == DIFFICULTY_SWALLOWING)
            detail = {"absent": "swallowing_absent", "resolved": "swallowing_resolved"}.get(
                observation["state"], "swallowing_question")
            if observation["temporal"] == "past":
                detail = "swallowing_history"
            return "medical_symptom", detail
        if swallowing["state"] == "present" and not (codes or changes):
            return "unknown", "swallowing_question"
        if not (codes or changes or feeling):
            if swallowing["state"] == "absent":
                return "unknown", "swallowing_able" if swallowing["inability"] else "swallowing_absent"
            if swallowing["state"] == "resolved":
                return "unknown", "swallowing_recovered" if swallowing["inability"] else "swallowing_resolved"
            return "unknown", "swallowing_question"
    if move == "explanation":
        return ("clarification", move) if (pending or conv["facts"]) else ("unknown", "clarification")
    if move == "reference" and (pending or conv["facts"]):
        return "clarification", move
    if understood.get("bowel_update") and not has_physical:
        return "clarification", "symptoms"
    if not has_physical and not changes and (feeling or re.search(r"\b(?:tu tu|tu sat|tu lam (?:hai|dau)|muon chet)\b", phrase)):
        return "emotional_support", "mental_health"
    if codes == {"fatigue"} and re.match(r"^(?:(?:toi|tui|minh|em) )?(?:khong|hong|chua) (?:biet|ro)(?: nua)?[, ]", phrase):
        return "unknown", "fatigue_question"
    if not has_physical and re.search(r"\bmet\b", phrase) and not re.search(r"\b(?:met moi|hut hoi|van dong|leo cau thang|di bo)\b", phrase):
        return "unknown", "fatigue_question"
    if (pending.get("field") == "temperature_c" and not has_physical and not changes and not conv.get("pending_paused")
            and re.fullmatch(r"(?:da[, ]+)?(?:chua(?: do)?|khong do|khong (?:nho|biet))(?: roi| dau)?", phrase)):
        return "clarification", "temperature_unavailable"
    # Match the kind of pending question before accepting a fragment.
    if understood.get("onset_correction"):
        return ("clarification", "onset_correction") if understood["onset_correction"][0] else ("unknown", "slot_reference")
    if understood.get("head_slot_answer"):
        return "clarification", "symptoms"
    about_time = duration_answer(text)
    if pending.get("field") in {"duration", "abdominal_duration"} and not has_physical:
        if about_time:
            return ("clarification", "symptoms") if onset_target(conv, pending) else ("unknown", "slot_reference")
        if recent_onset(text) and not onset_target(conv, pending) and not conv.get("pending_paused"):
            return "unknown", "slot_reference"
    active = conv["confirmed_symptoms"]
    if not (codes or changes or conv.get("pending_paused") or conv.get("focus") == "mental_health") and episode_answer(text):
        recent_focus = [code for code in visible_symptom_codes(active) if
                        conv["turn_count"] - conv["facts"][code]["turn"] <= 5 and
                        conv.get("last_other_report", -1) <= conv["facts"][code]["turn"]]
        if len(recent_focus) == 1 and len(visible_symptom_codes(active)) == 1:
            return "clarification", "episode_timing"
        if active:
            return "unknown", "episode_reference"
    continued_since = phrase.startswith("tu ") and phrase.endswith((" toi gio", " den gio", " toi bay gio", " toi nay"))
    if (about_time and (pending.get("symptom") or about_time[1] or continued_since or phrase.endswith(" van con"))
            and not has_physical and not changes and len(active) == 1
            and not conv.get("pending_paused") and conv.get("focus") != "mental_health"):
        mentioned_at = conv["facts"][active[0]]["turn"]
        if conv["turn_count"] - mentioned_at <= 4 and conv.get("last_other_report", -1) <= mentioned_at:
            return "clarification", "onset_revision"
    if (pending.get("field") in {"duration", "abdominal_duration"} and not conv.get("pending_paused")
            and onset_target(conv, pending) and re.fullmatch(r"(?:luc|khi) co (?:luc|khi) khong", phrase)):
        return "clarification", "intermittent"
    if (pending.get("field") in {"duration", "abdominal_duration"} and len(conv["confirmed_symptoms"]) == 1
            and not conv.get("pending_paused") and not has_physical
            and re.fullmatch(r"(?:moi bi )?" + CIRCUMSTANCE, phrase)):
        return "clarification", "onset_context"
    if pending.get("symptom") and not understood.get("mentions") and codes == {pending["symptom"]}:
        return "clarification", move or "symptoms"
    if (not (codes or changes or conv.get("pending_paused")) and conv["confirmed_symptoms"]
            and IMPACT_STATEMENT.search(phrase)):
        return "clarification", "symptoms"
    profile_report = re.search(r"\b(?:toi|tui|minh|em) (?:dang )?(?:(?:khong|chua) )?(?:mang thai|co thai|la nam|la nu)\b", phrase)
    if changes or has_physical or age or profile_report:
        return "medical_symptom", detail if detail in {"assessment", "care"} else "symptoms"
    if detail in {"assessment", "care"}:
        return "health_information", detail
    if (pending.get("field") in {"duration", "abdominal_duration"} and not conv.get("pending_paused")
            and re.fullmatch(r"(?:toi |tui |em |minh )?(?:khong|hong) (?:nho|chac)(?: ro)?", phrase)):
        return "clarification", "onset_unknown"
    if move in {"progress", "unchanged", "ongoing"} and (conv["facts"] or pending or conv.get("focus") == "mental_health"):
        return "clarification", move
    if move == "acknowledgement":
        if phrase in {"u", "uh", "um"}:
            return "unknown", "confirm_reference"
        return "casual", move
    if not (has_physical or feeling) and re.search(r"\bbuon ngu\b", phrase):
        return "unknown", "sleepiness_question"
    if conv.get("focus") == "mental_health" and (about_time or re.search(
            r"\b(?:ngu|tran troc|cong viec|gia dinh|ban be|ky thi|chuyen hoc)\b", phrase)):
        return "emotional_support", "mental_health"
    if understood.get("ambiguous_reference"):
        return "clarification", "clarification"
    if codes or SIGN_MENTION.search(phrase):
        return "medical_symptom", "symptoms"
    if pending and conv["facts"] and re.search(r"\b(?:(?:quanh|qanh) ron|tren ron|duoi ron|"
                                                r"anh huong|ngu|lam viec|sinh hoat)\b", phrase):
        return "clarification", "symptoms"
    if conv["facts"] and not conv.get("pending_paused") and (about_time or re.search(
            r"\b(?:ngu khong (?:yen|duoc)|khong ngu duoc|anh huong (?:den )?(?:viec )?(?:ngu|sinh hoat|lam viec))\b", phrase)):
        return "medical_symptom", "symptoms"
    if understood.get("unparsed_complaint"):
        physical_cue = re.search(r"\b(?:dau|nhuc|rat|xot|kho chiu|nghen|nuot|kho tho|nong|bung|hong|co|da|ran|ngot|choang|lung|nguc|ngua|mom|chan|ay ay)\b", phrase)
        if physical_cue or symptom_language_candidates(text, conv["facts"]) or clarification_candidate(text, conv["facts"]):
            return "medical_symptom", "symptoms"
    if pending and not conv.get("pending_paused"):
        if re.fullmatch(r"(?:(?:toi|tui|minh|em) )?(?:khong|hong) biet (?:mo ta|dien ta) (?:sao|the nao)", phrase):
            return "unknown", "description_help"
        if phrase in {"chua", "roi"}:
            return "unknown", "pending_mismatch"
    return "unknown", move or "clarification"


def side_reply(conv, text, detail):
    if detail == "unknown_medicine":
        return "Mình chưa rõ bạn đã dùng thuốc gì nên không thể nhận xét về liều. Nếu còn vỏ thuốc, bạn có thể xem lại tên và hàm lượng."
    if detail == "description_help":
        return "Bạn cứ kể cảm giác bằng lời của mình, hoặc bỏ qua chi tiết này nếu chưa rõ nhé."
    if detail == "separate_onsets":
        return "Mình hiểu các dấu hiệu xuất hiện ở những thời điểm khác nhau. Bạn có thể kể nhóm nào xuất hiện trước?"
    if detail == "past_age":
        return "Mình hiểu đây là tuổi trước kia nên sẽ giữ nguyên thông tin về tuổi hiện tại."
    if detail == "medication_quantity":
        # https://www.nhs.uk/conditions/poisoning/
        return ("Nếu nghi đã uống quá liều, hãy liên hệ cấp cứu ngay, đừng chờ mình trả lời. "
                "Chỉ biết số viên thì chưa thể đánh giá nguy cơ. Bạn đã uống thuốc gì, hàm lượng bao nhiêu và lúc nào?")
    if detail == "age_clarification":
        return "Bạn chỉ cần cho biết đã đủ 18 tuổi chưa, hoặc bỏ qua nếu chưa muốn chia sẻ."
    if detail == "record_instruction":
        return "Bạn có thể kể dấu hiệu đang thực sự gặp. Mình sẽ ghi theo lời bạn xác nhận."
    if detail == "ask_permission":
        return "Được chứ, bạn cứ hỏi tiếp nhé."
    if detail == "slot_reference":
        return "Bạn đang bổ sung thời điểm cho triệu chứng nào?"
    if detail == "pending_mismatch":
        return "Mình chưa gắn câu này với thông tin đang hỏi. Bạn có thể nói rõ muốn bổ sung chi tiết gì cho triệu chứng nào?"
    if detail == "semantic_unmapped":
        return "Mình đã ghi lại cách bạn mô tả để hỏi thêm. Cảm giác đó rõ nhất ở chỗ nào trên cơ thể?"
    phrase = dialogue_phrase(text)
    if detail == "wellbeing_question":
        return "Bạn thấy không khỏe trong người, đang không ổn về tinh thần, hay cả hai? Bạn có thể kể trước điều làm bạn khó chịu nhất."
    if detail == "appetite_question":
        return "Bạn thấy ít muốn ăn hơn thường ngày, hay vẫn muốn ăn nhưng món ăn có vị khác trước?"
    if detail == "swallowing_question":
        return ("Bạn thấy đau khi nuốt, hay thức ăn hoặc nước bị vướng và khó trôi? Nếu thực sự khó nuốt, bạn nên liên hệ "
                "cơ sở y tế sớm để được đánh giá. Nếu không nuốt được hoặc khó thở, hãy tìm trợ giúp khẩn cấp.\n\n"
                "[Nguồn NHS](https://www.nhs.uk/symptoms/swallowing-problems-dysphagia/)")
    if detail == "swallowing_absent":
        return "Mình ghi nhận bạn không gặp khó nuốt hoặc vướng khi nuốt. Bạn có thể kể thêm nếu còn khó chịu khác."
    if detail in {"swallowing_able", "swallowing_recovered"}:
        return "Mình ghi nhận bạn vẫn nuốt được. Hiện bạn còn thấy đau hoặc vướng khi nuốt không?"
    if detail == "swallowing_resolved":
        return "Mình ghi nhận trước đây bạn từng khó nuốt nhưng hiện đã hết. Hiện bạn còn khó chịu nào khác không?"
    if detail == "swallowing_history":
        return "Mình ghi nhận bạn từng khó nuốt. Hiện giờ bạn còn bị vướng hay khó trôi khi nuốt không?"
    if detail == "context_assessment":
        return "Bạn muốn mình nhận định về tình trạng sức khỏe hay giải thích chuyện nào vừa nói?"
    if detail == "episode_reference":
        return "Mốc vừa kể là của dấu hiệu nào? Bạn cho mình tên dấu hiệu để mình ghi thời điểm cho đúng nhé."
    if detail == "resume_emotional":
        return "Ừ, mình quay lại chuyện bạn đang cảm thấy thế nào nhé. Bạn muốn kể tiếp từ đâu?"
    if detail == "sleepiness_question":
        return "Mình nghe bạn nói đang buồn ngủ. Bạn muốn nghỉ một chút hay kể thêm về giấc ngủ gần đây?"
    if detail == "safety_answer":
        return "Cảm ơn bạn đã nói rõ. Mình vẫn ở đây nghe bạn. Điều gì có thể giúp bạn thấy được nâng đỡ hơn lúc này?"
    if detail == "safety_recheck":
        conv["safety_question"] = conv["turn_count"]
        return "Mình muốn chắc là mình hiểu ý bạn. " + SAFETY_QUESTION
    if detail == "mental_health":
        kind = emotion_kind(phrase)
        if re.fullmatch(r"(?:(?:toi|tui|minh|em) )?(?:muon|can) tam su(?: (?:mot )?chut| thoi)?", phrase):
            return "Mình có thể nghe bạn chia sẻ. Điều gì lúc này đang ảnh hưởng đến sức khỏe hoặc sinh hoạt của bạn?"
        if kind == "distress":
            conv["safety_question"] = conv["turn_count"]
            return "Nghe như lúc này bạn đang rất bế tắc. " + SAFETY_QUESTION
        if re.search(r"\b(?:tram cam|tam than|roi loan lo au)\b", phrase):
            return "Mình nghe bạn đang lo về sức khỏe tinh thần của mình. Cảm giác nào khiến bạn nghĩ đến điều đó? Để xác định nguyên nhân, bạn có thể trao đổi với chuyên gia sức khỏe tâm thần."
        if conv.get("focus") == "mental_health" and (duration := detail_duration(text)):
            return f"Bạn kể là “{duration}”. Trong khoảng thời gian đó, điều gì ảnh hưởng đến bạn nhiều nhất?"
        if kind and re.search(r"\b(?:da het|het|khong con|do|bot) (?:cam thay |thay )?"
                              r"(?:buon(?! (?:non|oi|ngu|tieu|di ngoai|di cau|cuoi))|lo lang|co don|be tac|cang thang)\b", phrase):
            return "Nghe bạn nói cảm giác ấy đã dịu đi. Bạn muốn kể thêm điều gì vừa thay đổi không?"
        if re.search(r"\b(?:ngu|tran troc)\b", phrase):
            return "Chuyện này còn theo bạn đến lúc đi ngủ nữa. Lúc nằm xuống, điều gì cứ quanh quẩn trong đầu bạn?"
        replies = (("Cảm giác muốn có người nghe mà chẳng biết tìm ai chắc khó chịu lắm. Bạn muốn kể từ đâu?",
                    "Mình đang nghe. Bạn muốn kể thêm về chuyện đang làm bạn thấy cô đơn không?") if kind == "lonely" else
                   ("Mình nghe bạn. Chuyện gì đang khiến bạn thấy nặng lòng nhất hôm nay?",
                    "Bạn cứ kể theo cách thấy thoải mái. Lúc đó có điều gì bạn mong người khác hiểu cho mình?",
                    "Ừ, mình vẫn ở đây nghe bạn. Bạn muốn kể tiếp chuyện vừa xảy ra hay nói về cảm giác lúc này?"))
        previous = next((m["content"] for m in reversed(conv.get("messages", [])) if m["role"] == "bot"), "")
        index = next((i + 1 for i, reply in enumerate(replies) if previous.startswith(reply)), 0)
        return replies[index % len(replies)]
    if detail == "greeting":
        return "Chào bạn, mình đây. Hôm nay bạn thế nào?"
    if detail == "farewell":
        return "Chào bạn nhé. Khi nào muốn nói chuyện tiếp, bạn cứ quay lại."
    if detail == "thanks":
        return "Ừ, mình rất vui vì giúp được bạn."
    if detail == "about":
        return "Mình là Y-AI. Mình có thể lắng nghe, giải thích thông tin sức khỏe và giúp bạn ghi lại những điều muốn trao đổi khi đi khám."
    if detail == "chat":
        return "Nghe vui quá! Có chuyện gì làm bạn vui vậy?" if "vui" in phrase or "cuoi" in phrase else "Ừ, mình đang nghe. Bạn muốn tám chuyện gì?"
    if detail == "pause":
        return "Ừ, mình tạm gác chuyện đó lại. Bạn muốn nói sang chuyện gì?"
    if detail == "off_topic":
        return "Chuyện này nằm ngoài phần mình biết rõ. Mình có thể nghe bạn chia sẻ, hoặc cùng bạn tìm hiểu một câu hỏi sức khỏe."
    if detail == "fatigue_question":
        return "Bạn thấy cơ thể đuối sức, hay gần đây có chuyện làm bạn mệt lòng?"
    if detail == "acknowledgement":
        return "Ừ, mình nghe đây. Bạn cứ kể tiếp khi sẵn sàng nhé."
    if detail == "confirm_reference" and conv.get("pending_question"):
        return "Ý bạn là câu mình hỏi lúc trước, hay chuyện mình vừa nói? Bạn nói rõ thêm một chút nhé."
    if detail == "condition_reference":
        return "Kết quả bạn vừa nói là của xét nghiệm nào? Bạn có thể cho mình tên xét nghiệm hoặc bệnh đang được kiểm tra."
    if detail == "vague":
        if conv.get("last_dialogue_move") == "vague":
            return "Bạn có thể nói về cảm giác trong lòng, hoặc chỉ vị trí khó chịu nếu là chuyện cơ thể."
        return "Khó tả cũng được. Bạn cứ bắt đầu từ chuyện vừa xảy ra, mình đang nghe."
    return "Mình chưa hiểu rõ ý bạn. Bạn muốn kể tiếp chuyện vừa rồi hay hỏi mình điều gì khác?"
