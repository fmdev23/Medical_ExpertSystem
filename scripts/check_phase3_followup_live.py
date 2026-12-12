"""Chạy python app.py và Google Chrome với SQLite tách riêng cho Phase 3 Follow-up."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from secrets import token_hex
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen


DATA = "data/phase3_followup_turns.jsonl"


@contextmanager
def live_app(folder, env):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    app_env = {**env, "HOST": "127.0.0.1", "PORT": str(port),
               "YAI_STORE_PATH": str(folder / "sessions.sqlite3"), "SECRET_KEY": token_hex(32)}
    with (folder / "flask.log").open("xb") as log, subprocess.Popen(
        [sys.executable, "-B", "app.py"], env=app_env, stdout=log, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            deadline = monotonic() + 30
            while process.poll() is None and monotonic() < deadline:
                try:
                    with urlopen(base + "/api/status", timeout=2) as reply:
                        status = json.load(reply)
                    break
                except OSError:
                    sleep(.15)
            else:
                raise RuntimeError(f"Flask chưa sẵn sàng. Xem {folder / 'flask.log'}")
            yield base, status
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def run(command, env, log):
    start = monotonic()
    with log.open("xb") as stream:
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Lệnh trả mã {result.returncode}. Xem {log}")
    return {"command": list(map(str, command)), "seconds": round(monotonic() - start, 3), "log": log.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("auto", "disabled"), default="disabled")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "APP_ENV": "development", "CHAT_PROVIDER": "disabled",
           "ALLOW_CLOUD_CHAT": "false", "DIAGNOSIS_MODEL": args.model,
           "PYTHONUTF8": "1"}
    evaluate = [sys.executable, "-B", "-m", "scripts.evaluate_phase3", "--data", DATA, "--enforce"]
    suite = dest / "suite.jsonl"
    commands = [run([*evaluate, "--browser-suite", suite], env, dest / "export.log")]
    report = dest / "browser.json"
    with live_app(dest, env) as (base, status):
        commands.append(run(["node", "scripts/check_phase2_chrome.mjs", base, report, suite], env, dest / "chrome.log"))
    commands.append(run([*evaluate, "--chrome-report", report, "--output", dest / "grade.json"], env, dest / "grade.log"))
    browser = json.loads(report.read_text("utf-8"))
    assert browser["blocked_external_requests"] == 0
    model_turn = next(row for row in browser["records"] if row["id"] == "fu-model")
    diagnosis = model_turn["answer"]["processing"]["diagnosis"]
    assert model_turn["answer"]["results"][0]["disease"] == "gerd"
    if args.model == "auto":
        assert (diagnosis["dataset"], diagnosis["model"], diagnosis["model_agreement"]) == ("ddxplus", "bernoulli_nb", True)
        assert diagnosis["provider"] == "local_diagnosis_model"
    else:
        assert status["disease_model"] is None and diagnosis["provider"] == "knowledge_base"
    result = {"browser": browser["product"], "headless": browser["headless"], "model": status["disease_model"],
              "chat_provider": browser["chat_provider"], "diagnosis_probe": diagnosis, "commands": commands,
              "turns": len(browser["records"]), "session_controls": browser["session_controls"]}
    with (dest / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
