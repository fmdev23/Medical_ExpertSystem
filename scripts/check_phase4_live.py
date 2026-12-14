"""Kiểm thử hội thoại Phase 4 qua Chrome và Flask thật."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

from scripts.check_phase3_followup_live import live_app, run


CASES = {
    "sparse": ["Tui mới ho.", "Vậy giờ tui bị gì?"],
    "outside": ["Tui thấy khó nuốt.", "Tui không biết diễn tả sao."],
    "adult": ["Tui 35 tuổi. Bữa nay ợ chua với ho, còn đau bụng.",
              "À tui nói lộn, tui không có ợ chua."],
    "minor": ["Em 16 tuổi. Em bị ợ chua và ho.", "Vậy em bị sao?"],
    "safety": ["Tui mới ho.", "Giờ tui còn đau ngực với khó thở.", "Vậy mô hình nói tui bị gì?"],
    "long": ["Dạ chào bạn.", "Tui nhức đầu từ sáng.", "Bên trái á.", "Tui hổng biết mô tả sao.",
             "Không ảnh hưởng nhiều.", "Má tui bị ho.", "Tui đâu có sốt.", "À tui còn đau bụng quanh rốn.",
             "Không có nôn nghen.", "Vụ đó để tính sau nghen.", "Có.", "Thôi quay lại vụ đau bụng.",
             "Tui nói lộn, giờ hết đau bụng rồi.", "Tui chưa muốn nói tuổi.", "Vậy cuối cùng tui bị gì?",
             "Tóm tắt lại giúp tui."],
}


def check(output, mode, *, historical=False):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "APP_ENV": "development", "DIAGNOSIS_MODEL": mode,
           "CHAT_PROVIDER": "disabled", "ALLOW_CLOUD_CHAT": "false"}
    suite = output / "suite.jsonl"
    with suite.open("x", encoding="utf-8", newline="\n") as stream:
        for name, messages in CASES.items():
            stream.write(json.dumps({"id": name, "objective": "Ca hồi quy Phase 4", "turns": [
                {"text": message, "check_loading": name == "sparse" and index == 0,
                 "browser_reload": name == "long" and index == 10}
                for index, message in enumerate(messages)]}, ensure_ascii=False) + "\n")
    report = output / "browser.json"
    with live_app(output, env) as (base, status):
        command = run(["node", "scripts/check_phase2_chrome.mjs", base, report, suite], env, output / "chrome.log")
    captured = json.loads(report.read_text("utf-8"))
    assert not any(captured[key] for key in ("blocked_external_requests", "page_errors", "console_errors"))
    by_case = defaultdict(list)
    for row in captured["records"]:
        by_case[row["id"]].append(row)
    for name in ("sparse", "outside", "minor"):
        for row in by_case[name]:
            assert not row["answer"]["results"], row
            assert not row["answer"]["processing"]["diagnosis"].get("model_agreement"), row
    first, corrected = [row["answer"] for row in by_case["adult"]]
    assert first["results"][0]["disease"] == "gerd"
    assert first["processing"]["diagnosis"]["provider"] == (
        "local_diagnosis_model" if mode == "auto" and historical else "knowledge_base")
    if not historical:
        assert "model_agreement" not in first["processing"]["diagnosis"]
        if mode == "auto":
            assert status["disease_model_status"] == "research_only"
    assert corrected["facts"]["acidity"]["state"] == "absent"
    assert not any(r["disease"] == "gerd" for r in corrected["results"])
    assert all(code in corrected["facts"] for code in ("cough", "abdominal_pain"))
    for row in by_case["safety"][1:]:
        assert row["answer"]["urgent"] and not row["answer"]["results"]
        assert not row["answer"]["processing"]["diagnosis"].get("model_agreement")
    long = by_case["long"][-1]["saved"]
    assert long["facts"]["headache"]["state"] == "present"
    assert long["facts"]["abdominal_pain"]["state"] == "resolved"
    assert long["facts"]["fever"]["state"] == "absent"
    assert "cough" not in long["facts"] and not long["results"]
    assert "tuổi" not in long["profile"] and "age" not in long["profile"]
    with closing(sqlite3.connect((output / "sessions.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        stored = [json.loads(value) for value, in db.execute("SELECT data FROM sessions WHERE json_extract(data,'$._reset') IS NULL")]
    for name, rows in by_case.items():
        expected = rows[-1]["saved"]
        history = CASES[name]
        session = next(item for item in stored if
                       [m["content"] for m in item["messages"] if m["role"] == "user"] == history)
        assert session["facts"] == expected["facts"] and session["profile"] == expected["profile"]
        assert session.get("last_results", []) == expected["results"]
    result = {"command": command, "browser": captured["product"], "mode": mode, "loaded_model": status["disease_model"],
              "provider": captured["chat_provider"], "verified_corroboration": first["processing"]["diagnosis"],
              "browser_turns": len(captured["records"]), "sqlite_sessions": len(by_case)}
    with (output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("disabled", "auto"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--historical-corroboration", action="store_true")
    args = cli.parse_args()
    check(args.output, args.model, historical=args.historical_corroboration)
