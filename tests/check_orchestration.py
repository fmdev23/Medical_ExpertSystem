"""Đối chiếu hội thoại mẫu với Chrome, SQLite và phiên sau khi khởi động lại."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from scripts.check_phase2_1_1_restart import session
from scripts.check_phase3_followup_live import live_app, run
from scripts.check_phase5_3_1_live import verify_sqlite
from scripts.evaluate_phase5_3_1 import timing
from scripts.live_qa import CREDENTIALS, credentials, write_record
from tests.test_orchestration import cases


def scenarios(cloud):
    selected = ("D01", "D08", "F21") if cloud else ("D01", "D03", "D05", "D08", "F12", "F14", "L4", "L5", "L6")
    fixture = {item["id"]: item["turns"] for item in cases()}
    for name in selected:
        turns = []
        for spec in fixture[name]:
            age = spec["age"]
            turn = {"text": spec["text"], "facts": spec["facts"], "exactFacts": True,
                    "profile": {"age": age if isinstance(age, int) else None,
                                "age_group": age if isinstance(age, str) else None}}
            if spec.get("resume"):
                turn["action"] = "assessment"
            if "reply" in spec:
                turn["replyIncludes"] = [spec["reply"]]
            if spec.get("pending") == "age":
                turn.update(pendingField="age", reload=True)
            for key in ("results", "urgent"):
                if key in spec:
                    turn[key] = spec[key]
            turns.append(turn)
        if name == "L4":
            turns[7]["screenshot"] = "hai-nhom-dau-hieu"
        if name in {"F12", "F14"}:
            # Cùng một số sau khi làm rõ tuổi và sau khi đổi sang chuyện dùng thuốc.
            active = name == "F12"
            turns[-1].update(reload=True, replyIncludes=["18 tuổi" if active else "hàm lượng"])
            turns.append({"text": "22", "facts": turns[-1]["facts"], "exactFacts": True,
                          "profile": {"age": 22 if active else None, "age_group": None},
                          "results": 1 if active else 0})
            if active:
                turns[-1]["action"] = "assessment"
        if name == "D01" and not cloud:
            turns[-1]["screenshot"] = "tiep-tuc-nhan-dinh"
            turns.append({"text": "Thật ra em dưới 18 tuổi.", "facts": turns[-1]["facts"], "exactFacts": True,
                          "profile": {"age": None, "age_group": "minor"}, "results": 0,
                          "replyIncludes": ["nhi khoa"], "reload": True})
        yield {"id": name, "turns": turns}


def restart(folder, env):
    folder.mkdir()
    with live_app(folder, env, cookie_secret="") as (base, _):
        port = urlsplit(base).port
        first, other = session(port), session(port)
        for text in ("Tui bị ho và sổ mũi", "Vậy tui bị gì?"):
            first("/api/chat", {"message": text})
        other("/api/chat", {"message": "Em đau bụng"})
        before = [client("/api/case") for client in (first, other)]
        assert before[0]["followup"]["field"] == "age"
    with live_app(folder, env, cookie_secret="", port=port, log_name="restart.log"):
        assert before == [client("/api/case") for client in (first, other)]
        first("/api/chat", {"message": "Hai mươi bốn."})
        restored = first("/api/case")
        assert restored["profile"]["age"] == 24 and restored["dialogue"]["action"] == "assessment"
        assert restored["results"] and restored["facts"] == before[0]["facts"]
        first("/api/reset", {})
        assert first("/api/case")["turn"] == 0 and other("/api/case") == before[1]
    write_record(folder / "result.json", {"before": before, "restored": restored, "reset_isolated": True})


def verify(folder, cloud, *, scenarios_for_run=scenarios, pace_ms=None):
    folder.mkdir(parents=True, exist_ok=False)
    key = credentials(False, ("GROQ_API_KEY",))["GROQ_API_KEY"] if cloud else ""
    if cloud and not key:
        raise ValueError("Thiếu cấu hình Groq")
    driver = {k: v for k, v in os.environ.items() if k not in CREDENTIALS}
    env = dict(driver, CHAT_PROVIDER="semantic" if cloud else "disabled", APP_ENV="development",
               ALLOW_CLOUD_CHAT=str(cloud).lower(), GROQ_API_KEY=key, GROQ_MODEL="openai/gpt-oss-20b",
               YAI_TRACE_TURNS="1", DIAGNOSIS_MODEL="auto")
    suite = folder / "suite.json"
    report = folder / "browser.json"
    if pace_ms is None:
        pace_ms = 17000 if cloud else 0
    write_record(suite, {"cloud": cloud, "pace_ms": pace_ms, "cases": list(scenarios_for_run(cloud))})
    with live_app(folder, env) as (base, status):
        run(["node", "scripts/check_phase5_3_chrome.mjs", base, report, suite], driver, folder / "chrome.log")
    evidence = json.loads(report.read_text("utf8"))
    rows = evidence["records"]
    checked = verify_sqlite(folder / "sessions.sqlite3", rows)
    if not cloud:
        restart(folder / "restart", env)
    result = {"browser": evidence["product"], "turns": len(rows), "sqlite": checked,
              "model": status["disease_model_status"], "errors": evidence["errors"],
              "latency": timing([row["ms"] for row in rows]),
              "calls": [row["semantic"] for row in rows if row.get("semantic")]}
    write_record(folder / "result.json", result)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.output.resolve(), args.cloud)
