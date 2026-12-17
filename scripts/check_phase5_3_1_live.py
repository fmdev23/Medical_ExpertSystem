"""Kiểm thử Google Chrome và SQLite trên Flask thật với hội thoại tổng hợp."""

import argparse
import json
import os
from pathlib import Path
import sqlite3

from scripts.check_phase3_followup_live import live_app, run
from scripts.evaluate_phase5_3_1 import timing
from scripts.live_qa import CREDENTIALS, credentials, write_record
from semantic_cloud import token_for


def browser_cases(cloud):
    headache = {"headache": "present"}
    safety = {"id": "canh-bao", "turns": [
        {"text": "Tui đang đau ngực và khó thở.", "facts": {"chest_pain": "present", "shortness_of_breath": "present"},
         "urgent": True},
    ]}
    first = {"text": "Tui đau đầu hai bên thái dương.", "facts": headache, "pendingField": "duration"}
    if cloud:
        return [
            {"id": "groq-giai-ngu-canh", "turns": [first,
                {"text": "Nhớ ra rồi, từ sáng.", "facts": headache, "assistedOnset": "từ sáng"}]},
            {"id": "groq-cam-xuc", "turns": [{"text": "Mình chẳng biết nói nỗi buồn này với ai.", "facts": {}, "exactFacts": True}]},
            safety,
        ]
    urinary = {**headache, "burning_urination": "present", "frequent_urination": "present"}
    multiple = {**urinary, "abdominal_pain": "present", "nausea": "present"}
    corrected = {**multiple, "frequent_urination": "absent"}
    return [
        {"id": "ho-so-tich-luy", "initialScreenshot": "01-truoc-trieu-chung", "summaryScreenshot": "06-da-tai-tom-tat",
         "summaryIncludes": ["Khởi phát đau đầu — Mới bị đây", "Tiểu nhiều / thường xuyên: Không có", "Buồn nôn: Đã hết"],
         "turns": [first,
             {"text": "Mới bị đây.", "facts": headache, "details": {"headache": {"duration": "Mới bị đây"}},
              "answeredField": "onset", "screenshot": "03-sau-tra-loi-cau-hoi"},
             {"text": "Tui tiểu buốt với tiểu nhiều.", "facts": urinary, "exactFacts": True},
             {"text": "Đau bụng từng cơn và buồn nôn.", "facts": multiple, "exactFacts": True,
              "screenshot": "02-nhieu-trieu-chung"},
             {"text": "Không phải tiểu nhiều, tôi nói nhầm.", "facts": corrected, "exactFacts": True,
              "screenshot": "04-sau-dinh-chinh"},
             {"text": "Tôi không còn buồn nôn nữa.", "facts": {**corrected, "nausea": "resolved"},
              "exactFacts": True, "screenshot": "05-sau-khi-trieu-chung-het"}]},
        safety,
    ]


def verify_sqlite(path, browser_rows):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        snapshots = [json.loads(row[0]) for row in db.execute("SELECT data FROM sessions")]
    final_turns = {row["scenario"]: row for row in browser_rows}
    checked = []
    for name, last in final_turns.items():
        # Nhiều phiên có thể cùng kết thúc bằng một câu ngắn như “22”.
        # So khớp lịch sử còn lưu, không dùng kết quả cần kiểm tra để chọn phiên.
        sent = [row["text"] for row in browser_rows if row["scenario"] == name]
        matches = []
        for case in snapshots:
            if case.get("turn_count") != last["turn"]:
                continue
            saved = [m["content"] for m in case.get("messages", []) if m["role"] == "user"]
            if saved and saved == sent[-len(saved):]:
                matches.append(case)
        if len(matches) != 1:
            raise AssertionError(f"{name} không có đúng một trạng thái SQLite khớp phiên Chrome")
        case, = matches
        if "profile" in last and case.get("profile", {}) != last["profile"]:
            raise AssertionError(f"{name} không nhất quán hồ sơ giữa API và SQLite")
        if (case["facts"], case["pending_question"], bool(case.get("urgent")), case.get("last_other_flags", [])) != (
                last["facts"], last["pending"], bool(last["safety"]["self_flags"]), last["safety"]["other_person_flags"]):
            raise AssertionError(f"{name} không nhất quán giữa API và SQLite")
        for field in ("affect_context", "fact_transitions"):
            if field in last and case.get(field, []) != last[field]:
                raise AssertionError(f"{name} không nhất quán SQLite ở {field}")
        checked.append({"scenario": name, "turn": case["turn_count"], "pending": case.get("question_context"),
                        "last_question": case.get("last_question")})
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--prompt-missing", action="store_true")
    args = parser.parse_args()
    key = ""
    if args.cloud:
        credentials(args.prompt_missing, ("GROQ_API_KEY",))
        key = token_for("groq")
        if not key:
            parser.error("Thiếu cấu hình Groq chính thức")
    env = {name: value for name, value in os.environ.items() if name not in CREDENTIALS}
    env.update(CHAT_PROVIDER="semantic" if args.cloud else "disabled", ALLOW_CLOUD_CHAT=str(args.cloud).lower(),
               DIAGNOSIS_MODEL="auto", DIAGNOSIS_CHECKPOINT="", GROQ_MODEL="openai/gpt-oss-20b", APP_ENV="development",
               YAI_TRACE_TURNS="1")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    suite = output / "suite.json"
    write_record(suite, {"cloud": args.cloud, "cases": browser_cases(args.cloud), "pace_ms": 13000 if args.cloud else 0})
    evidence_file = output / "browser.json"
    with live_app(output, {**env, **({"GROQ_API_KEY": key} if args.cloud else {})}) as (base, status):
        run(["node", "scripts/check_phase5_3_chrome.mjs", base, evidence_file, suite], env, output / "chrome.log")
    evidence = json.loads(evidence_file.read_text("utf-8"))
    records = evidence["records"]
    checked = verify_sqlite(output / "sessions.sqlite3", records)
    summary = {"model": status["disease_model"], "model_status": status["disease_model_status"],
               "turns": len(records), "browser": evidence["product"], "captures": evidence["captures"], "sqlite": checked,
               "latency": timing([row["ms"] for row in records]), "console_errors": evidence["errors"],
               "transports": sorted({row["transport"] for row in records}),
               "semantic": [row["semantic"] for row in records if row.get("semantic")],
               "semantic_uses": [row["trace"]["steps"]["CONTEXT_RESOLUTION"]["semantic_use"] for row in records]}
    write_record(output / "result.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
