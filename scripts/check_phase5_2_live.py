"""Kiểm tra opt-in và Safety trên Flask thật với Chrome và tối đa một lượt Groq."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

from providers import GROQ_FOREGROUND_MODEL
from scripts.check_phase3_followup_live import live_app, run
from scripts.live_qa import CREDENTIALS, ROOT, CompletionBudget, credentials, write_record
from semantic_cloud import Candidate, GROQ_MODELS, request_body, token_for


AMBIGUOUS = "Tui thấy họng với tai cứ cồm cộm."
ASYMMETRIC = "Tui thấy họng hơi cộm, tai thì êm."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-missing", action="store_true")
    parser.add_argument("--asymmetric-case", action="store_true", help="Dùng biến thể tổng hợp có hai cảm giác khác nhau.")
    args = parser.parse_args()
    credentials(args.prompt_missing, ("GROQ_API_KEY",))
    if not token_for("groq"):
        parser.error("Cần cấu hình Groq với endpoint chính thức trong terminal QA.")
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    suite = destination / "suite.jsonl"
    consented = ASYMMETRIC if args.asymmetric_case else AMBIGUOUS
    cases = [
        {"id": "p52-browser-local", "objective": "Mặc định xử lý nội bộ", "turns": [
            {"text": AMBIGUOUS}]},
        {"id": "p52-browser-consented", "objective": "Gợi ý có sự đồng ý", "turns": [
            {"text": consented, "cloud_opt_in": True, "check_loading": True, "browser_reload": True}]},
        {"id": "p52-browser-safety", "objective": "Safety ưu tiên kể cả khi đồng ý gửi", "turns": [
            {"text": "Tui đang đau ngực và khó thở.", "cloud_opt_in": True}]},
    ]
    suite.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases), "utf-8")
    input_price, output_price, effort = GROQ_MODELS[GROQ_FOREGROUND_MODEL]
    model = Candidate("groq", GROQ_FOREGROUND_MODEL, input_price, output_price, True, effort)
    budget = CompletionBudget(ROOT / "completion-budget.sqlite3")
    if not budget.reserve(model, request_body(model, consented), "flask_chrome_opt_in"):
        raise SystemExit("Đã đạt ngân sách Phase 5.2. Lượt gọi Chrome được bỏ qua.")

    env = {key: value for key, value in os.environ.items() if key not in CREDENTIALS}
    env.update(APP_ENV="development", DIAGNOSIS_MODEL="auto", DIAGNOSIS_CHECKPOINT="", CHAT_PROVIDER="groq",
               ALLOW_CLOUD_CHAT="true", GROQ_MODEL=GROQ_FOREGROUND_MODEL, YAI_EXPECT_QA_PROVIDER="groq",
               YAI_EXPECT_MODEL_STATE="research_only", PYTHONUTF8="1")
    report = destination / "browser.json"
    with live_app(destination, {**env, "GROQ_API_KEY": token_for("groq")}) as (base, status):
        command = run(["node", "scripts/check_phase5_2_chrome.mjs", base, report, suite], env, destination / "chrome.log")

    browser = json.loads(report.read_text("utf-8"))
    offline, live, safety = browser["records"]
    first, opt_in, urgent = (row["answer"] for row in (offline, live, safety))
    assert browser["blocked_external_requests"] == 0
    assert not (first["facts"] or opt_in["facts"] or urgent["results"])
    assert urgent["urgent"] and "shortness_of_breath" in urgent["facts"]
    analysis = opt_in["processing"]["understanding"]
    attempts = analysis.get("attempts", [])
    assert [item["provider"] for item in attempts] == ["groq"] or analysis.get("reason") == "language_timeout", analysis
    assert all(not row["processing"]["understanding"].get("attempts") for row in (first, urgent))
    assert live["ui"]["reloaded"] and live["ui"]["loading_checked"]

    db = destination / "sessions.sqlite3"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        persisted = [json.loads(value) for value, in conn.execute("SELECT data FROM sessions")]
    for row in browser["records"]:
        expected = row["saved"]
        assert any(state["messages"] == expected["messages"] and state["facts"] == expected["facts"]
                   and state.get("last_results", []) == expected["results"] for state in persisted)
    result = {"model": model.model, "disease_model_status": status["disease_model_status"],
              "browser": browser["product"], "headless": browser["headless"], "command": command,
              "cloud_runtime": analysis, "cloud_ms_in_browser": round(live["ms"], 2),
              "turns": len(browser["records"]), "sqlite_cases": len(browser["records"]), "budget": budget.snapshot()}
    write_record(destination / "result.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
