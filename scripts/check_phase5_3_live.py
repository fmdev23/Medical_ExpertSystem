"""Lái Chrome trên Flask thật với phiên tổng hợp và SQLite riêng của Phase 5.3."""

import argparse
import json
import os
from pathlib import Path
from statistics import median, quantiles

from scripts.check_phase3_followup_live import live_app, run
from scripts.live_qa import CREDENTIALS, credentials, write_record
from semantic_cloud import token_for


def turn(text, **states):
    return {"text": text, "facts": states}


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
               DIAGNOSIS_MODEL="auto", DIAGNOSIS_CHECKPOINT="", GROQ_MODEL="openai/gpt-oss-20b", APP_ENV="development")
    cases = [
        {"id": "hoi-thoai", "turns": [turn("Muốn tâm sự."), turn("Tôi thấy trong lòng không khỏe."),
            turn("Đau đầu hai bên thái dương.", headache="present"), turn("Mới bị hồi sáng.", headache="present"),
            turn("Có lúc chóng mặt nữa.", dizziness="present"),
            {**turn("Giờ đỡ chóng mặt rồi.", headache="present", dizziness="present"), "trend": True},
            turn("Không phải tôi, mẹ tôi mới bị.", dizziness="unknown", headache="present")]},
        {"id": "tieu-hoa", "turns": [turn("Trong bụng khó chịu.", abdominal_discomfort="present"),
            turn("Kiểu ăn cay xong nó còn cồn cào ở bụng, lâu lâu thấy buồn nôn nữa á.",
                 abdominal_discomfort="present", nausea="present"),
            turn("Tui khum non.", vomiting="absent"), turn("Không còn buồn nôn nữa.", nausea="resolved"),
            turn("Tôi nên làm gì?")]},
        {"id": "canh-bao", "turns": [{**turn("Tui đang đau ngực và khó thở."), "urgent": True}]},
        {"id": "reset", "turns": [turn("Tui khum sốt, tui bị ho.", fever="absent", cough="present")], "reset": True},
    ]
    if args.cloud:
        cases = [{"id": "cloud", "turns": [turn("Tôi thấy trong lòng không khỏe."), turn("Mình thấy buồn quá."),
                  turn("Tui đau đầu và sổ mũi.", headache="present", runny_nose="present"),
                  turn("Từ hồi sáng.", headache="present"), {**turn("Tui đang đau ngực và khó thở."), "urgent": True}]},
                 {"id": "cloud-dien-dat-moi", "turns": [turn("Yết hầu như giấy nhám.")]}]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    suite = output / "suite.json"
    write_record(suite, {"cloud": args.cloud, "cases": cases})
    browser = output / "browser.json"
    with live_app(output, {**env, **({"GROQ_API_KEY": key} if args.cloud else {})}) as (base, state):
        result = run(["node", "scripts/check_phase5_3_chrome.mjs", base, browser, suite], env, output / "chrome.log")
    evidence = json.loads(browser.read_text("utf-8"))
    times = [row["ms"] for row in evidence["records"]]
    summary = {"mode": "cloud" if args.cloud else "offline", "turns": len(times), "browser": evidence["product"],
               "p50_ms": round(median(times), 2), "p95_ms": round(quantiles(times, n=100, method="inclusive")[94], 2),
               "semantic_statuses": [row["semantic"] for row in evidence["records"] if row.get("semantic")],
               "diagnostic_checkpoint": state["disease_model_status"], "browser_run": result}
    write_record(output / "result.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
