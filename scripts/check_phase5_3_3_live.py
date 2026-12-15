"""Chạy Flask, Chrome và kiểm tra snapshot SQLite của các phiên tổng hợp 5.3.3."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from scripts.check_phase2_1_1_restart import session
from scripts.check_phase3_followup_live import live_app, run
from scripts.check_phase5_3_1_live import verify_sqlite
from scripts.evaluate_phase5_3_1 import timing
from scripts.evaluate_phase5_3_3 import MODEL, cases
from scripts.live_qa import CREDENTIALS, credentials, write_record


def suite_for(cloud):
    fixture = {item["id"]: item for item in cases()}
    selections = (("D02", "nhieu-dau-hieu-va-cam-xuc"), ("D09", "uu-tien-safety"), ("F08", "giu-moc-giao-dem")
                  ) if cloud else (("F01", "tieng-viet-mien-tay"), ("F06", "met-va-kho-ngu"),
                                   ("F12", "hoi-thoai-15-luot"), ("F13", "hoi-thoai-11-luot"))
    scenarios = []
    for case, name in selections:
        turns = [{"text": row["text"], "facts": row["facts"], "exactFacts": True,
                  **{field: row[field] for field in ("urgent", "affect") if field in row}}
                 for row in fixture[case]["turns"]]
        if case == "D02":
            turns[0]["screenshot"] = "01-chrome-ghi-nhan-va-lang-nghe"
            turns[0]["replyIncludes"] = ["đau đầu", "khó ngủ", "bất an"]
        if case == "F12":
            turns[1]["answeredField"] = "onset"
            turns[6]["screenshot"] = "02-chrome-giu-ho-so-khi-doi-chu-de"
            turns[10]["screenshot"] = "03-chrome-ho-da-het"
        if case == "F08":
            turns[0]["details"] = {"restlessness": {"duration": "Hai đêm nay"}}
        scenario = {"id": name, "turns": turns}
        if case == "F12":
            scenario.update(summaryScreenshot="04-chrome-tai-tom-tat",
                            summaryIncludes=["Đau đầu: Đã hết", "Đau bụng: Đang có"])
        scenarios.append(scenario)
    return {"cloud": cloud, "cases": scenarios, "pace_ms": 18_000 if cloud else 0}


def check_restart(folder, env):
    folder.mkdir()
    local = {**env, "CHAT_PROVIDER": "disabled", "ALLOW_CLOUD_CHAT": "false"}
    with live_app(folder, local, cookie_secret="") as (base, _):
        port = urlsplit(base).port
        request, isolated = session(port), session(port)
        for message in ("Tui ho khan.", "Hồi năm ngoái tui từng ho nữa.", "Tui buồn quá mà giờ lại đau đầu."):
            request("/api/chat", {"message": message})
        isolated("/api/chat", {"message": "Tui đang đau ngực và khó thở."})
        before = [client("/api/case") for client in (request, isolated)]
    with live_app(folder, local, port=port, cookie_secret="", log_name="flask-restart.log"):
        after = [client("/api/case") for client in (request, isolated)]
        assert before == after
        assert after[0]["affect_context"][0]["kind"] == "sadness"
        assert after[0]["historical_mentions"][0]["code"] == "cough"
        assert after[0]["facts"]["cough"]["state"] == "present"
        assert after[1]["urgent"] and not after[0]["urgent"]
        request("/api/reset", {})
        assert request("/api/case")["turn"] == 0 and isolated("/api/case") == after[1]
    result = {"restored_sessions": len(after), "snapshots": after, "reset_isolated": True}
    write_record(folder / "result.json", result)
    return len(after)


def verify(output, *, cloud=False, model="auto"):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    key = credentials(False, ("GROQ_API_KEY",))["GROQ_API_KEY"] if cloud else ""
    if cloud and not key:
        raise ValueError("Thiếu GROQ_API_KEY cho chế độ Chrome trực tiếp.")
    browser_env = {name: value for name, value in os.environ.items() if name not in CREDENTIALS}
    env = {**browser_env, "APP_ENV": "development", "DIAGNOSIS_MODEL": model, "DIAGNOSIS_CHECKPOINT": "",
           "CHAT_PROVIDER": "semantic" if cloud else "disabled", "ALLOW_CLOUD_CHAT": str(cloud).lower(),
           "GROQ_MODEL": MODEL, "GROQ_API_KEY": key, "YAI_TRACE_TURNS": "1"}
    suite = output / "suite.json"
    report = output / "browser.json"
    write_record(suite, suite_for(cloud))
    with live_app(output, env) as (base, status):
        run(["node", "scripts/check_phase5_3_chrome.mjs", base, report, suite], browser_env, output / "chrome.log")
    evidence = json.loads(report.read_text("utf-8"))
    rows = evidence["records"]
    sqlite = verify_sqlite(output / "sessions.sqlite3", rows)
    calls = [row["semantic"] for row in rows if row.get("semantic")]
    applied = [step["code"] for row in rows for step in row.get("reconciliation") or [] if step["status"] == "applied"]
    if cloud:
        assert any(call["status"] == "ok" for call in calls) and "restlessness" in applied
        assert any(item["source"] == "groq" for row in rows for item in row["turn_semantics"]["affect"])
    restored = None if cloud else check_restart(output / "restart", env)
    result = {"browser": evidence["product"], "turns": len(rows), "sqlite": sqlite, "restored_sessions": restored,
              "model_status": status["disease_model_status"], "checkpoint": status["disease_model"],
              "console_errors": evidence["errors"], "captures": evidence["captures"],
              "transport": sorted({row["transport"] for row in rows}), "calls": calls, "semantic_facts": applied,
              "latency": timing([row["ms"] for row in rows])}
    write_record(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--model", choices=("auto", "disabled"), default="auto")
    args = parser.parse_args()
    print(json.dumps(verify(args.output, cloud=args.cloud, model=args.model), ensure_ascii=False))
