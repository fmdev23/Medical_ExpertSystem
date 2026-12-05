"""Y-AI research application. Core inference works without external AI services."""
import copy
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode=True
PROJECT_ROOT=Path(__file__).resolve().parent

# Direct launch uses the project's Python even if the terminal uses another one.
if __name__=="__main__":
    local_python=PROJECT_ROOT/".venv"/"Scripts"/"python.exe"
    if local_python.is_file() and Path(sys.prefix).resolve()!=local_python.parent.parent.resolve():
        raise SystemExit(subprocess.call([str(local_python),"-B",str(Path(__file__).resolve()),*sys.argv[1:]]))


def load_environment(path=None):
    path=Path(path) if path else PROJECT_ROOT/".env"
    if path.is_file():
        for line in path.read_text("utf-8-sig").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key,value=line.split("=",1)
                key=key.strip()
                if key.replace("_","").isalnum():
                    os.environ.setdefault(key,value.strip().strip("\"'"))


load_environment()

from flask import Flask, Response, jsonify, render_template, request, session
from werkzeug.exceptions import HTTPException
from conversation import (
    FACT_STATE_LABELS, dialogue_move, merge_facts, new_conversation,
    reported_condition_updates, reported_condition_views, understand_turn,
)
from chatbot import (FIELDS, INFORMATIONAL_INTENTS, MENTAL_CONTEXT_SIGNS, assess_case, chat_intent, compose_reply, contextual_assessment, detail_duration, dialogue_reply, focus_reply, guidance,
                     mental_health_concern, next_question, remember, reported_definitions, understand_automatic, update_profile)
from diagnosis import local_model
from diagnosis_data import DEMO_LABELS
from knowledge_base import get_knowledge_status
from medical_entities import original_annotations, report_entities
from nlp import extract_symptoms_with_context, fold_text, format_temperature, split_subject_views, symptoms_to_vietnamese
from safety import assess_safety, emergency_reply
from storage import Store

app = Flask(__name__)
configured_secret = os.environ.get("SECRET_KEY")
if os.environ.get("APP_ENV") == "production" and not configured_secret:
    raise RuntimeError("SECRET_KEY must be configured for production")
app.config.update(SECRET_KEY=configured_secret or secrets.token_hex(32),
                  MAX_CONTENT_LENGTH=16_384, SESSION_COOKIE_HTTPONLY=True,
                  SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=os.environ.get("APP_ENV") == "production",
                  STORE_PATH=os.environ.get("YAI_STORE_PATH", str(Path(__file__).parent / ".runtime" / "yai.sqlite3")))
_store_cache = {}
_store_lock = threading.Lock()
_rates = defaultdict(deque)
_rate_lock = threading.Lock()


def get_store():
    path = app.config["STORE_PATH"]
    with _store_lock:
        if path not in _store_cache:
            _store_cache[path] = Store(path)
    return _store_cache[path]


def get_session_data():
    if "sid" not in session:
        session["sid"] = secrets.token_urlsafe(32)
    return get_store().load(session["sid"]) or new_conversation()


def save_session(conv):
    get_store().save(session["sid"], conv)


def clear_session():
    if session.get("sid"):
        get_store().delete(session["sid"])
    session.clear()


def detect_intent(text):
    norm = fold_text(text).strip(" .,;:!?")
    if norm in {"reset", "lam lai", "bat dau lai", "xoa het", "clear"}:
        return "reset"
    if norm in {"xin chao", "chao", "hello", "hi", "hey", "start"}:
        return "greeting"
    if norm in {"help", "huong dan", "giup toi", "ho tro"}:
        return "help"
    return "symptom"


@app.before_request
def validate_origin_and_limit():
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
            return jsonify(error="origin_not_allowed", reply="Yêu cầu không hợp lệ."), 403
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify(error="origin_not_allowed", reply="Yêu cầu không hợp lệ."), 403
        if not app.testing:
            now = time.monotonic()
            with _rate_lock:
                if len(_rates) > 1000:
                    for key in list(_rates):
                        if not _rates[key] or now - _rates[key][-1] > 60:
                            del _rates[key]
                queue = _rates[request.remote_addr or "local"]
                while queue and now - queue[0] > 60:
                    queue.popleft()
                if len(queue) >= 60:
                    return jsonify(error="rate_limit", reply="Vui lòng chờ một lát rồi thử lại."), 429
                queue.append(now)


def payload():
    if not request.is_json:
        return None
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def bad_request():
    return jsonify(error="invalid_request", reply="Nội dung phải là chuỗi từ 1 đến 2000 ký tự.", results=[], symptoms=[]), 400


@app.errorhandler(Exception)
def handle_error(error):
    if isinstance(error, HTTPException):
        return jsonify(error="invalid_request", reply="Yêu cầu không hợp lệ."), error.code
    logging.getLogger(__name__).error("Request failed: %s", type(error).__name__)
    return jsonify(error="internal_error", reply="Không xử lý được yêu cầu. Vui lòng thử lại."), 500


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    data = payload()
    if data is None or not isinstance(data.get("message"), str) or not 0 < len(data["message"].strip()) <= 2000:
        return bad_request()
    message = data["message"].strip()
    intent = detect_intent(message)
    if intent == "reset":
        clear_session()
        return jsonify(reply="Đã làm mới hội thoại. Bạn hãy mô tả triệu chứng hiện tại.", intent="reset", symptoms=[], denied=[], resolved=[], results=[], turn=0)
    if intent in {"greeting", "help"}:
        conv=get_session_data()
        reply="Chào bạn! Bạn có thể kể điều đang khó chịu, từ khi nào, hoặc hỏi tiếp về tình trạng vừa trao đổi. Mình sẽ giữ bối cảnh; bạn không cần chọn chế độ hay bấm nút trả lời."
        urgent = bool(conv.get("urgent"))
        if urgent:
            reply = emergency_reply(conv.get("safety_flags", ()))
        remember(conv,message,reply)
        save_session(conv)
        return jsonify(reply=reply, intent=intent, urgent=urgent, results=conv.get("last_results", []),
                       symptoms=symptoms_to_vietnamese(conv["confirmed_symptoms"]))
    conv = get_session_data()
    conv["method"] = "auto"
    conv["turn_count"] += 1
    original_message = message
    self_view, other_reports = split_subject_views(message)
    message = self_view.text
    other_flags = set()
    other_entities = []
    for report in other_reports:
        other_case = new_conversation()
        extracted = extract_symptoms_with_context(report.text, allow_other_subject=True)
        merge_facts(other_case, extracted)
        other_flags.update(assess_safety(report.text, other_case)["flags"])
        other_entities.extend(report_entities(report, original_message, extracted, other=True))
    definitions = reported_definitions()
    if other_reports and not message:
        conv["last_other_report"] = conv["turn_count"]
        current_flags = conv.get("safety_flags", [])
        flags = sorted(other_flags | set(current_flags))
        urgent = bool(conv.get("urgent") or other_flags)
        if conv.get("urgent"):
            reply = emergency_reply(current_flags)
        elif other_flags:
            reply = emergency_reply(other_flags, other_person=True)
        else:
            reply = "Mô tả có nhắc đến người khác. Bạn có thể bắt đầu phiên mới để ghi riêng triệu chứng của người đó."
        remember(conv, original_message, reply)
        save_session(conv)
        return jsonify(reply=reply, urgent=urgent, safety={"urgent":urgent, "flags":flags, "review_status":"research_unvalidated"}, facts=conv["facts"],
                       symptoms=symptoms_to_vietnamese(conv["confirmed_symptoms"]),
                       denied=symptoms_to_vietnamese(conv["denied_symptoms"]),
                       resolved=symptoms_to_vietnamese(conv["resolved_symptoms"]),
                       unknown=symptoms_to_vietnamese(conv.get("unknown_symptoms", [])),
                       language_entities=sorted(other_entities, key=lambda item: item["span"]),
                       reported_conditions=reported_condition_views(conv, definitions),
                       processing=conv.get("processing", {}), followup=None,
                       pending_question=None if urgent else conv.get("pending_question"),
                       results=[] if urgent else conv.get("last_results", []))
    conversational_intent = chat_intent(message)
    informational = conversational_intent in INFORMATIONAL_INTENTS
    changes = {} if informational else reported_condition_updates(message, conv, definitions)
    excluded_terms = {alias for code in changes for alias in definitions[code]["aliases"]}
    baseline_case = copy.deepcopy(conv)
    baseline_understood = understand_turn(message, baseline_case, excluded_terms=excluded_terms)
    codes = {code for field in FIELDS.values() for code in baseline_understood.get(field, ())}
    move = dialogue_move(message)
    if changes or (codes and (move != "vague" or codes != set(baseline_understood.get("unknown", ())))):
        move = None
    if move:
        conversational_intent = move
        informational = False
    mental_followup = (
        conv.get("focus") == "mental_health" and not changes and not baseline_understood.get("unparsed_complaint")
        and codes <= MENTAL_CONTEXT_SIGNS and (codes or conversational_intent in {"assessment", "care"} or detail_duration(message))
    )
    mental = not informational and (mental_health_concern(message) or mental_followup)
    if mental:
        for field in FIELDS.values():
            baseline_understood[field] = [code for code in baseline_understood.get(field, ()) if code not in MENTAL_CONTEXT_SIGNS]
    if not informational:
        merge_facts(baseline_case, baseline_understood)
    baseline_guard = assess_safety(message, baseline_case)
    understood = baseline_understood
    if (not informational and not move and not mental and not changes and not other_flags
            and not baseline_guard["urgent"] and not conv.get("urgent")
            and "mentions" in baseline_understood and (baseline_understood.get("unparsed_complaint")
                                                      or not contextual_assessment(baseline_case))):
        understood = understand_automatic(message, conv, baseline_understood)
    if conversational_intent=="symptoms" and understood.get("language_intent") in {"assessment","care","thanks","about"}:
        conversational_intent=understood["language_intent"]
    informational = conversational_intent in INFORMATIONAL_INTENTS
    conv["profile_updates"] = {}
    if not informational:
        conv["pending_question"] = baseline_case["pending_question"]
        if not mental:
            update_profile(conv, message, understood)
        merge_facts(conv, understood)
    if changes:
        reports = conv.setdefault("reported_conditions", {})
        for code, item in changes.items():
            previous = reports.get(code, {}).get("state")
            if previous in {"test_positive", "clinician_reported"} and item["state"] in {"reported", "suspected"}:
                item["state"] = previous
            reports[code] = item
        if (conv.get("pending_question") or {}).get("condition") in changes:
            conv["pending_question"] = None
    guard = assess_safety(message, conv)
    # A warning is retained for this session; a language model or later unrelated
    # message cannot silently dismiss an earlier safety event.
    guard["urgent"] = guard["urgent"] or baseline_guard["urgent"] or bool(conv.get("urgent"))
    guard["flags"] = sorted(set(guard["flags"] + baseline_guard["flags"] + conv.get("safety_flags", [])))
    present = conv["confirmed_symptoms"]
    denied = symptoms_to_vietnamese(conv["denied_symptoms"])
    resolved = symptoms_to_vietnamese(conv["resolved_symptoms"])
    newly_resolved = symptoms_to_vietnamese([code for code in conv["resolved_symptoms"]
                                             if conv["facts"][code]["turn"] == conv["turn_count"]])
    display = symptoms_to_vietnamese(present)
    diagnosis = {"provider": "safety_rules" if guard["urgent"] else "not_requested"}
    inference = {"results": [], "uncertain": True, "gap": 0}
    followup = None
    if guard["urgent"]:
        conv["pending_question"] = None
        reply = emergency_reply(guard["flags"])
    elif other_flags:
        reply = emergency_reply(other_flags, other_person=True)
    elif understood.get("ambiguous_reference"):
        conversational_intent = "clarification"
        reply = "Bạn đang nói triệu chứng nào đã hết? Bạn có thể nêu tên triệu chứng giúp mình."
    else:
        profile = conv.get("profile", {})
        if (present or profile.get("temperature_c") is not None) and profile.get("age", 18) >= 18:
            matched = assess_case(conv)
            if matched is not None:
                inference = matched
                diagnosis = matched["diagnosis"]
            else:
                diagnosis = {"provider": "knowledge_base", "status": "uncertain"}
        suggestions = understood.get("language_suggestions", [])
        has_update = changes or conv["profile_updates"] or any(understood.get(field) for field in FIELDS.values())
        clarify = (conversational_intent == "symptoms" and not has_update
                   and (not suggestions or inference.get("priority"))
                   and (present or conv.get("reported_conditions") or conv.get("pending_question")
                        or understood.get("unparsed_complaint")))
        if move:
            reply = dialogue_reply(conv, inference, move, message, understood)
        elif mental or clarify:
            if mental:
                conv["pending_question"] = None
            conversational_intent = "mental_health" if mental else "clarification"
            reply = focus_reply(conv, inference, conversational_intent, message)
        else:
            if ((conversational_intent == "symptoms" and (present or suggestions or changes))
                or (conversational_intent == "assessment" and changes)):
                followup = next_question(conv, inference, suggestions)
            reply = compose_reply(conv, inference, conversational_intent, message)
            if followup:
                reply += "\n\n" + ("Để phân biệt rõ hơn: " if followup["kind"] == "differential" else "") + followup["text"]
        if not move and (mental or (has_update and not informational)):
            conv["focus"] = "mental_health" if mental else "symptoms"
        elif clarify:
            conv.pop("focus", None)
    if newly_resolved and not guard["urgent"]:
        reply += "\n\nĐã ghi nhận triệu chứng đã hết: " + ", ".join(newly_resolved) + "."
    temperature = conv["profile_updates"].get("temperature_c")
    if (temperature is not None and not guard["urgent"]
            and diagnosis.get("pattern") != "high_measured_temperature"):
        reply = f"Mình ghi nhận nhiệt độ bạn báo là {format_temperature(temperature)}.\n\n" + reply
    if other_flags:
        diagnosis = {"provider": "safety_rules"}
    wording={"status":"not_used","provider":"safety_rules" if guard["urgent"] or other_flags else "knowledge_base"}
    if conversational_intent in {"symptoms", "assessment", "care"} and diagnosis.get("status") == "shown" and diagnosis["provider"] == "local_diagnosis_model":
        wording = {"reply": reply, "status": "ready", "provider": "local_diagnosis_model"}
    conv["wording_status"] = wording["status"]
    processing={"understanding":understood.get("analysis",{"provider":"dictionary"}), "diagnosis": diagnosis,
                "response_provider":wording["provider"],"response_status":wording["status"],
                "fallback_reason":wording.get("reason"),"attempts":wording.get("attempts",[]),"knowledge_grounded":True}
    conv["processing"]=processing
    summaries = [{k: r.get(k) for k in ["disease", "family", "name_vi", "confidence", "score_type", "review_status", "severity", "see_doctor", "supporting", "missing_all", "sources"]} for r in inference["results"]]
    for result in summaries:
        result["supporting_names"] = symptoms_to_vietnamese(result.get("supporting") or [])
        result["missing_names"] = symptoms_to_vietnamese(result.get("missing_all") or [])
    conv["urgent"] = guard["urgent"]
    conv["safety_flags"] = guard["flags"]
    conv["last_results"] = summaries
    conv["last_dialogue_move"] = move
    remember(conv,original_message,reply)
    save_session(conv)
    def event(item):
        return "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"
    literal_entities = sorted(other_entities + report_entities(self_view, original_message, understood),
                              key=lambda item: item["span"])
    delivered_guard = ({**guard, "urgent": True, "flags": sorted(set(guard["flags"]) | other_flags),
                        "other_person_flags": sorted(other_flags)} if other_flags else guard)
    events = [event(dict(type="meta", symptoms=display, denied=denied, resolved=resolved,
                         urgent=delivered_guard["urgent"], safety=delivered_guard, uncertain=inference["uncertain"],
                         unknown=symptoms_to_vietnamese(conv.get("unknown_symptoms",[])),
                         turn=conv["turn_count"], intent="symptom", conversation_intent=conversational_intent,
                         llm_fallback=wording["status"]=="fallback",processing=processing,
                         followup=followup, pending_question=None if other_flags else conv.get("pending_question"), facts=conv["facts"],
                         language_entities=literal_entities,
                         language_candidates=original_annotations(
                             self_view, original_message, understood.get("language_candidates", ())),
                         reported_conditions=reported_condition_views(conv, definitions))),
              event(dict(type="text",content=reply)), event(dict(type="done",results=summaries))]
    return Response(iter(events), content_type="text/event-stream; charset=utf-8", headers={"Cache-Control":"no-cache", "X-Accel-Buffering":"no"})


@app.post("/api/reset")
def reset():
    clear_session()
    return jsonify(status="ok")


@app.get("/api/status")
def status():
    model = local_model()
    return jsonify(status="running", version="7.0-simple", nlp_version="3.0.3", session_type="server-side-sqlite",
                   backend="Sourced assessment + DDXPlus cross-check" if model else "Sourced assessment",
                   clinical_validation="not_established",
                   disease_scope=sorted({code for topic in guidance() for code in topic["diseases"]}),
                   disease_model={"dataset": model["dataset"], "model": model["model"],
                                  "disease_scope": sorted(DEMO_LABELS[label][0] for label in model["policy"])} if model else None,
                   reported_condition_scope=sorted(reported_definitions()),
                   knowledge_base=get_knowledge_status(), time=datetime.now(timezone.utc).isoformat())


@app.get("/api/case")
def case_summary():
    conv = get_store().load(session["sid"]) if session.get("sid") else None
    conv = conv or new_conversation()
    from nlp import SYMPTOM_DISPLAY
    lines = ["Y-AI — TÓM TẮT THÔNG TIN TRƯỚC KHI KHÁM", "Số lượt: " + str(conv["turn_count"])]
    if conv.get("profile",{}).get("duration"):
        lines.append("Thời gian bạn đã mô tả: " + conv["profile"]["duration"])
    if conv.get("profile", {}).get("abdominal_duration"):
        lines.append("Thời gian đau bụng: " + conv["profile"]["abdominal_duration"])
    if (temperature := conv["profile"].get("temperature_c")) is not None:
        lines.append("Nhiệt độ đã báo — " + format_temperature(temperature))
    for key,label in [("impact","Mức ảnh hưởng sinh hoạt"),("headache_side","Vị trí đau đầu"),
                      ("headache_quality","Tính chất đau đầu"),("abdominal_location","Vị trí đau bụng")]:
        if conv.get("profile",{}).get(key):
            lines.append(label+": "+str(conv["profile"][key]))
    lines += ["", "Dữ kiện hiện tại:"]
    lines += [SYMPTOM_DISPLAY.get(code,code) + ": " + FACT_STATE_LABELS[fact["state"]] for code,fact in conv["facts"].items()]
    reports = reported_condition_views(conv, reported_definitions())
    if reports:
        lines += ["", "Thông tin bệnh do bạn cung cấp"]
        lines += [report["name"] + " · " + report["label"] for report in reports]
    if conv.get("last_results"):
        provider = conv.get("processing", {}).get("diagnosis", {}).get("provider")
        title = "Nhận định từ mô hình DDXPlus" if provider == "local_diagnosis_model" else "Kết quả đối chiếu theo luật"
        lines += ["", title]
        lines += [r["name_vi"] for r in conv["last_results"]]
    if conv.get("urgent"):
        lines += ["", "Phiên có cảnh báo cần ưu tiên đánh giá y tế. Không chờ kết quả đối chiếu của ứng dụng."]
    lines += ["", "Tóm tắt phục vụ trao đổi thông tin trước khi khám."]
    return jsonify(summary_text="\n".join(lines), urgent=bool(conv.get("urgent")), facts=conv["facts"], symptoms=symptoms_to_vietnamese(conv["confirmed_symptoms"]),
                   denied=symptoms_to_vietnamese(conv["denied_symptoms"]),
                   resolved=symptoms_to_vietnamese(conv["resolved_symptoms"]),
                   unknown=symptoms_to_vietnamese(conv.get("unknown_symptoms", [])),
                   method=conv.get("method", "dictionary"), turn=conv["turn_count"],
                   results=conv.get("last_results", []), followup=conv.get("pending_question"), reported_conditions=reports,
                   messages=conv.get("messages", []), profile=conv.get("profile", {}),
                   processing=conv.get("processing",{}),
                   notice="Tóm tắt dữ kiện của phiên, không phải bệnh án hoặc kết luận chẩn đoán.")


@app.get("/api/providers/status")
def provider_status():
    from providers import chat_configuration
    return jsonify(chat=chat_configuration())


if __name__ == "__main__":
    local_model()
    app.run(host=os.environ.get("HOST","127.0.0.1"),port=int(os.environ.get("PORT","10000")),debug=False,threaded=True)
