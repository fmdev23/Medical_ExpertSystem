"""Thử nghiệm đề xuất trích xuất. Flask không gọi module này."""

import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError

from chatbot import duration_answer
from medical_entities import report_entities
from nlp import SYMPTOM_DISPLAY, extract_symptoms_with_context, fold_text, split_subject_views
from providers import STATES, _request_json, enabled
from symptom_slots import episode_length, headache_location, stated_frequency


MODEL = "deepseek/deepseek-v4.1-flash-1017-free"
BASE_URL = "https://api.tokenrouter.com/v1"
INTENTS = {"medical_symptom", "clarification", "emotional_support", "casual", "off_topic", "health_information", "unknown"}
SUBJECTS = {"self", "other", "mixed", "none", "unknown"}
SLOT_FIELDS = {"onset": "duration", "location": "location", "episode_duration": "episode_duration",
               "frequency": "frequency", "trigger": "circumstance", "intensity": "severity", "progression": "trend"}
PROMPT = (
    'Trích xuất dữ kiện trong lượt hội thoại tổng hợp. Chỉ trả về một vật thể JSON '
    '{"intent":"...", "subject":"...", "facts":[{"code":"...", "state":"...", "subject":"self", '
    '"evidence":"..."}], "slots":[{"code":"...", "field":"...", "value":"...", "evidence":"..."}]}. '
    'Chép nguyên văn evidence từ lượt hiện tại. Một evidence chỉ xuất hiện một lần. '
    'Pending chỉ giúp tìm đích khi lượt thực sự trả lời câu hỏi đó. Tách người nói và người khác. '
    'Câu giả định, trích dẫn, cảm xúc và hỏi kiến thức không xác nhận triệu chứng. '
    'Nếu không có căn cứ trả mảng rỗng. Phân biệt thời lượng mỗi cơn với khởi phát và tần suất. '
    'Không trả lời người dùng, không đề xuất chẩn đoán và không đưa khuyến nghị y tế.'
)


class ShadowBlocked(ValueError):
    """Thiếu điều kiện gọi thử bên ngoài."""


def provider_configuration():
    if not enabled("YAI_SHADOW_ENABLED"):
        raise ShadowBlocked("shadow_disabled")
    key = os.getenv("TOKENROUTER_API_KEY", "").strip()
    if not key:
        raise ShadowBlocked("missing_api_key")
    url = os.getenv("TOKENROUTER_BASE_URL", BASE_URL).rstrip("/")
    model = os.getenv("TOKENROUTER_MODEL", MODEL)
    # Chỉ gửi credential đến đúng dịch vụ và model miễn phí đã khảo sát.
    if url != BASE_URL or model != MODEL:
        raise ShadowBlocked("unverified_endpoint_or_model")
    return url, model, key


def _exact_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate_json_key")
    return obj


def _proposal_identity(item, kind, text, states, slot_fields):
    names = {"code", "state", "subject", "evidence"} if kind == "facts" else {"code", "field", "value", "evidence"}
    if type(item) is not dict or set(item) != names or any(type(v) is not str or not v.strip() for v in item.values()):
        raise ValueError("invalid_schema")
    if item["code"] not in SYMPTOM_DISPLAY:
        raise ValueError("unknown_symptom")
    if len(item["evidence"]) > 180 or text.count(item["evidence"]) != 1:
        raise ValueError("invalid_evidence")
    if kind == "facts":
        if item["state"] not in states or item["subject"] not in {"self", "other"}:
            raise ValueError("invalid_fact")
        return item["subject"], item["code"]
    if item["field"] not in slot_fields or len(item["value"]) > 100:
        raise ValueError("invalid_slot")
    return item["code"], item["field"]


def decode_proposal(content, text, *, states=STATES, slot_fields=SLOT_FIELDS, extra_fields=(), legacy_fields=(), partial=False):
    if type(content) is not str or len(content) > 12000:
        raise ValueError("invalid_payload")
    result = json.loads(content, object_pairs_hook=_exact_keys)
    required = {"intent", "subject", "facts", "slots"}
    if (type(result) is not dict or set(result) not in (required, required | set(extra_fields), required | set(legacy_fields))
            or type(result["intent"]) is not str or result["intent"] not in INTENTS
            or type(result["subject"]) is not str or result["subject"] not in SUBJECTS):
        raise ValueError("invalid_schema")
    rejected = 0
    for kind in ("facts", "slots"):
        rows = result[kind]
        if type(rows) is not list or len(rows) > 12:
            raise ValueError("invalid_schema")
        seen, conflicts = {}, set()
        for item in rows:
            try:
                identity = _proposal_identity(item, kind, text, states, slot_fields)
            except ValueError:
                if not partial:
                    raise
                rejected += 1
                continue
            if identity in seen:
                if not partial:
                    raise ValueError("duplicate_proposal")
                conflicts.add(identity)
                rejected += 1
            else:
                seen[identity] = item
        if partial:
            rejected += len(conflicts)
            result[kind] = [item for identity, item in seen.items() if identity not in conflicts]
    if partial:
        result["rejected_items"] = rejected
    return result


def request_proposal(text, pending, known, *, timeout=4):
    url, model, key = provider_configuration()
    if not 0 < len(text) <= 800:
        raise ShadowBlocked("test_turn_out_of_scope")
    data = {"intent_choices": sorted(INTENTS), "subject_choices": sorted(SUBJECTS),
            "symptom_codes": sorted(SYMPTOM_DISPLAY), "slot_fields": sorted(SLOT_FIELDS),
            "known_codes": sorted(known), "pending": pending, "text": text}
    body = {"model": model, "max_tokens": 768, "temperature": 0,
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]}
    start = perf_counter()
    proposal = None
    try:
        response = _request_json(url + "/chat/completions", body, {"Authorization": "Bearer " + key}, timeout=timeout)
        choice = response["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("incomplete_output")
        candidate = decode_proposal(choice["message"]["content"], text)
        if key in json.dumps(candidate, ensure_ascii=False):
            raise ValueError("credential_in_output")
        proposal = candidate
        status = "ok"
    except HTTPError as error:
        status = f"http_{error.code}"
        error.close()
    except (TimeoutError, URLError) as error:
        status = "timeout" if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError) else "unavailable"
    except OSError:
        status = "unavailable"
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        status = "invalid_output"
    return {"status": status, "latency_ms": round((perf_counter() - start) * 1000, 3), "proposal": proposal}


def _supported_mentions(text):
    own, others = split_subject_views(text)
    reports = [(own, False), *((view, True) for view in others)]
    return [item for view, other in reports
            for item in report_entities(view, text, extract_symptoms_with_context(view.text, allow_other_subject=other), other=other)
            if item["entity_type"] == "SYMPTOM"]


def _grounded_mentions(text, items, mentions):
    grounded = []
    for item in items:
        lo = text.index(item["evidence"])
        hi = lo + len(item["evidence"])
        if any(m["code"] == item["code"] and m.get("experiencer") == item["subject"]
               and m.get("state") == item["state"] and m.get("temporal") == "current"
               and lo <= m["span"][0] < m["span"][1] <= hi for m in mentions):
            grounded.append(item)
    return grounded


def _proven_slot(slot, text, before, after, mentions):
    code, field, evidence = slot["code"], slot["field"], slot["evidence"]
    start = text.index(evidence)
    if after.get("facts", {}).get(code, {}).get("state") != "present":
        return False
    if any(m["experiencer"] == "other" for m in mentions):
        return False
    pending = before.get("followup") or {}
    pending_fields = {"headache_side": "location", "headache_episode": "episode_duration",
                      "duration": "onset", "abdominal_duration": "onset"}
    active = [key for key, value in before.get("facts", {}).items() if value["state"] == "present"]
    target = {"headache_side": "headache", "headache_episode": "headache", "abdominal_duration": "abdominal_pain"}.get(
        pending.get("field"), pending.get("target_symptom") or (active[0] if len(active) == 1 else None))
    valid_answer = (not (before.get("dialogue") or {}).get("pending_paused") and code == target
                    and field == pending_fields.get(pending.get("field")))
    explicit = [m for m in mentions if m["experiencer"] == "self" and m["state"] == "present"]
    if not valid_answer:
        # Yêu cầu cùng một mệnh đề và đúng một triệu chứng có thể nhận slot.
        own = [m["code"] for m in explicit if not any(mark in text[min(start, m["span"][0]):max(start, m["span"][1])]
                                                     for mark in ",;.!?")]
        if set(own) != {code}:
            return False
    sample = text if valid_answer else evidence
    if field == "location" and code == "headache":
        value = headache_location(sample, standalone=valid_answer)
    elif field == "episode_duration" and code == "headache":
        value = episode_length(sample, answer=valid_answer)
    elif field == "onset":
        value = duration_answer(sample)
    elif field == "frequency":
        value = stated_frequency(evidence, standalone=True)
    else:
        return False
    if not value or fold_text(value[0]) != fold_text(slot["value"]):
        return False
    fragment = value[1] if field in {"location", "episode_duration"} else value[0]
    return not valid_answer or fold_text(fragment) in fold_text(evidence)


def shadow_additions(proposal, text, before, after, primary):
    """Lọc đề xuất chỉ để so sánh. Trả giá trị rời, giữ nguyên hai snapshot."""
    if primary in {"health_information", "emotional_support", "casual", "off_topic"} or (
            after.get("urgent") or after.get("safety", {}).get("other_person_flags")
            or after.get("safety", {}).get("review") or after.get("safety", {}).get("other_person_review")):
        return {"facts": [], "slots": [], "rejected": len(proposal["facts"]) + len(proposal["slots"])}
    mentions = _supported_mentions(text)
    grounded = _grounded_mentions(text, proposal["facts"], mentions)
    facts = [item for item in grounded if item["subject"] == "self" and item["code"] not in after["facts"]]
    proven = [item for item in proposal["slots"] if _proven_slot(item, text, before, after, mentions)]
    slots = [item for item in proven if SLOT_FIELDS[item["field"]] not in after["facts"].get(item["code"], {})]
    return {"facts": facts, "slots": slots,
            "rejected": len(proposal["facts"]) - len(grounded) + len(proposal["slots"]) - len(proven)}
