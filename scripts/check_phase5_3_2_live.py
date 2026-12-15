"""Chạy Flask thật và Chrome qua các lượt có nhiều ý định tổng hợp."""

import argparse
import json
import os
from pathlib import Path

from scripts.check_phase3_followup_live import live_app, run
from scripts.check_phase5_3_1_live import verify_sqlite
from scripts.evaluate_phase5_3_1 import timing
from scripts.evaluate_phase5_3_2 import cases
from scripts.live_qa import CREDENTIALS, credentials, write_record
from semantic_cloud import token_for


def suite_for(cloud):
    rows = {case["id"]: case["turns"] for case in cases()}
    names = {"D01": "trieu-chung-va-cam-xuc", "D07": "lich-su-trieu-chung", "V05": "cach-noi-mien-tay",
             "V17": "loi-trich-dan", "D10": "safety"}
    scenarios = []
    for code in ("D01", "V05", "D10") if cloud else ("D01", "D07", "V05", "V17", "D10"):
        turns = [{"text": turn["text"], "facts": turn["facts"], "exactFacts": True,
                  **{key: turn[key] for key in ("affect", "urgent") if key in turn}} for turn in rows[code]]
        scenario = {"id": names[code], "turns": turns}
        if code == "D01":
            turns[0]["screenshot"] = "01-nghe-cam-xuc"
            turns[0]["replyIncludes"] = ["rầu", "mệt"]
            turns[1]["details"] = {"fatigue": {"duration": "sáng nay"}}
            turns[1]["answeredField"] = "onset"
            scenario.update(initialScreenshot="00-truoc-khi-nhap", summaryScreenshot="02-tai-tom-tat",
                            summaryIncludes=["Khởi phát mệt mỏi", "Đau bụng: Đang có"])
        scenarios.append(scenario)
    return {"cloud": cloud, "cases": scenarios, "pace_ms": 15000 if cloud else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud", action="store_true")
    args = parser.parse_args()
    if args.cloud:
        credentials(False, ("GROQ_API_KEY",))
        if not token_for("groq"):
            parser.error("Thiếu GROQ_API_KEY trong cấu hình Groq chính thức")
    env = {name: value for name, value in os.environ.items() if name not in CREDENTIALS}
    env.update(CHAT_PROVIDER="semantic" if args.cloud else "disabled", ALLOW_CLOUD_CHAT=str(args.cloud).lower(),
               DIAGNOSIS_MODEL="auto", DIAGNOSIS_CHECKPOINT="", GROQ_MODEL="openai/gpt-oss-20b", APP_ENV="development",
               YAI_TRACE_TURNS="1")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    suite = output / "suite.json"
    write_record(suite, suite_for(args.cloud))
    browser = output / "browser.json"
    with live_app(output, {**env, **({"GROQ_API_KEY": token_for("groq")} if args.cloud else {})}) as (base, app_status):
        run(["node", "scripts/check_phase5_3_chrome.mjs", base, browser, suite], env, output / "chrome.log")
    evidence = json.loads(browser.read_text("utf-8"))
    rows = evidence["records"]
    calls = [row["semantic"] for row in rows if row.get("semantic")]
    if args.cloud and not any(item["status"] == "ok" for item in calls):
        raise RuntimeError("Chrome có đường fallback nhưng chưa có bằng chứng Groq thành công")
    result = {"turns": len(rows), "browser": evidence["product"], "model_status": app_status["disease_model_status"],
              "checkpoint": app_status["disease_model"], "latency": timing([row["ms"] for row in rows]),
              "sqlite": verify_sqlite(output / "sessions.sqlite3", rows), "console_errors": evidence["errors"],
              "captures": evidence["captures"], "semantic": calls, "transport": sorted({row["transport"] for row in rows}),
              "verified_style_count": sum(bool(row.get("wording")) for row in rows)}
    write_record(output / "result.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
