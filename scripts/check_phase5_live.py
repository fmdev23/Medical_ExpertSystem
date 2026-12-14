"""Kiểm thử fallback và khôi phục qua Flask thật, Chrome và SQLite QA."""
import argparse
from contextlib import closing, contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
from threading import Thread
from time import monotonic, sleep
from urllib.parse import urlsplit

from scripts.check_phase2_1_1_restart import session
from scripts.check_phase3_followup_live import live_app, run


MODEL_STATES = {"auto": "research_only", "disabled": "disabled",
                "missing": "checkpoint_missing", "corrupt": "hash_mismatch"}
PROVIDER_ERRORS = {"unavailable": {"model_not_loaded"}, "timeout": {"timeout", "language_timeout"},
                   "malformed": {"invalid_or_rejected_output"}}
DEFAULT_CASES = {
    "fallback": ["Tui thấy vùng họng với bụng kỳ kỳ khó tả.", "Tui hiện bị đau ngực và khó thở."],
    "adult": ["Tui 35 tuổi. Bữa nay ợ chua với ho, còn đau bụng.", "Tui nói nhầm, không có ợ chua."],
}


@contextmanager
def local_provider(mode):
    """Fault fixture on loopback using technical dialogue only."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, payload):
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            calls.append(self.path)
            loaded = [] if mode == "unavailable" else [{"id": "qa-local"}]
            self.send_json({"models": [{"type": "llm", "loaded_instances": loaded}]})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            calls.append(self.path)
            if mode == "timeout":
                sleep(5)
                return
            self.send_json({"choices": [{"finish_reason": "stop", "message": {"content": "không phải JSON"}}]})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield endpoint, calls
        finally:
            server.shutdown()
            worker.join()


def default_suite(output):
    path = output / "suite.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for identifier, messages in DEFAULT_CASES.items():
            stream.write(json.dumps({"id": identifier, "objective": "Kiểm đường chạy và fallback",
                                     "turns": [{"text": text} for text in messages]}, ensure_ascii=False) + "\n")
    return path


def check(mode, output, suite, *, port=0):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "APP_ENV": "development", "DIAGNOSIS_MODEL": "disabled" if mode == "disabled" else "auto",
           "DIAGNOSIS_CHECKPOINT": "", "CHAT_PROVIDER": "disabled", "ALLOW_CLOUD_CHAT": "false",
           "YAI_EXPECT_MODEL_STATE": MODEL_STATES.get(mode, "research_only"), "YAI_EXPECT_QA_PROVIDER": "disabled",
           "PYTHONUTF8": "1"}
    if mode in {"missing", "corrupt"}:
        fixture = output / "qa.joblib"
        if mode == "corrupt":
            fixture.write_bytes(b"QA fixture, not a joblib file\n")
        env["DIAGNOSIS_CHECKPOINT"] = str(fixture)
    suite = suite or default_suite(output)
    report = output / "browser.json"
    fixture = local_provider(mode) if mode in PROVIDER_ERRORS else nullcontext((None, []))
    with fixture as (endpoint, calls):
        if endpoint:
            env.update(CHAT_PROVIDER="lmstudio", LMSTUDIO_BASE_URL=endpoint,
                       LMSTUDIO_MODEL="qa-local", YAI_EXPECT_QA_PROVIDER="lmstudio")
        started = monotonic()
        with live_app(output, env, port=port, cookie_secret="") as (base, status):
            startup_seconds = round(monotonic() - started, 3)
            command = run(["node", "scripts/check_phase2_chrome.mjs", base, report, suite], env, output / "chrome.log")
    data = json.loads(report.read_text("utf-8"))
    assert data["blocked_external_requests"] == 0
    assert status["disease_model_status"] == env["YAI_EXPECT_MODEL_STATE"]
    records = data["records"]
    assert records and all(not row["answer"]["processing"].get("diagnosis", {}).get("model_agreement") for row in records)
    scenarios = {item["id"]: item["turns"] for item in map(json.loads, suite.read_text("utf-8").splitlines())}
    for row in records:
        spec = scenarios[row["id"]][row["turn"] - 1]
        answer = row["answer"]
        for sign, expected in spec.get("expect_facts", {}).items():
            assert answer["facts"].get(sign, {}).get("state") == expected, (row["id"], row["turn"], sign)
        if "expect_urgent" in spec:
            assert answer["urgent"] is spec["expect_urgent"], (row["id"], row["turn"], answer["safety"])
        if "expect_review" in spec:
            assert spec["expect_review"] in [item["sign"] for item in answer["safety"]["review"]]
        if "expect_report" in spec:
            code, state = spec["expect_report"]
            assert any(item["id"] == code and item["state"] == state for item in answer["reported_conditions"])
    if mode in PROVIDER_ERRORS:
        row, alert = (item for item in records if item["id"] == "fallback")
        understood = row["answer"]["processing"]["understanding"]
        assert understood["provider"] == "knowledge_base" and understood["reason"] in PROVIDER_ERRORS[mode], understood
        assert not row["answer"]["facts"] and alert["answer"]["urgent"] and not alert["answer"]["results"]
        expected_calls = ["/api/v1/models"] if mode == "unavailable" else ["/api/v1/models", "/v1/chat/completions"]
        assert calls == expected_calls, calls
    if any(row["id"] == "adult" for row in records):
        first = next(row for row in records if row["id"] == "adult")
        assert first["answer"]["results"][0]["disease"] == "gerd"
        assert first["answer"]["processing"]["diagnosis"]["provider"] == "knowledge_base"
    with closing(sqlite3.connect((output / "sessions.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        stored = [json.loads(value) for value, in db.execute("SELECT data FROM sessions")]
    latest = {row["id"]: row["saved"] for row in records}
    controls = data.get("session_controls", {})
    persisted = 0
    for expected in latest.values():
        match = next((item for item in stored if item.get("messages") == expected["messages"]), None)
        if match is not None:
            assert (match["facts"], match["profile"], match.get("last_results", [])) == (
                expected["facts"], expected["profile"], expected["results"])
            persisted += 1
    assert persisted or controls.get("reset")
    result = {"mode": mode, "status": status["disease_model_status"], "command": command, "browser": data["product"],
              "headless": data["headless"], "cold_start_seconds": startup_seconds, "turns": len(records),
              "cases": len(latest), "sqlite_retained_cases_checked": persisted, "session_controls": controls,
              "provider": data["chat_provider"], "local_fixture_requests": calls}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(result, ensure_ascii=False))


def restart(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "APP_ENV": "development", "DIAGNOSIS_MODEL": "auto", "DIAGNOSIS_CHECKPOINT": "",
           "CHAT_PROVIDER": "disabled", "ALLOW_CLOUD_CHAT": "false"}
    with live_app(output, env, cookie_secret="") as (base, _):
        port = urlsplit(base).port
        requests = [session(port), session(port)]
        for request, text in zip(requests, ("Tui bị đau ngực và khó thở.", "Tui bị ho sáng giờ.")):
            request("/api/case")
            request("/api/chat", {"message": text})
        before = [request("/api/case") for request in requests]
    with live_app(output, env, port=port, cookie_secret="", log_name="flask-restart.log"):
        restored = [request("/api/case") for request in requests]
        assert restored == before
        requests[0]("/api/reset", {})
        assert requests[0]("/api/case")["turn"] == 0 and requests[1]("/api/case") == restored[1]
    result = {"restored_sessions": len(restored), "configured_secret": False,
              "reset_isolated": True, "flags_before_restart": restored[0]["safety"]["self_flags"]}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=(*MODEL_STATES, *PROVIDER_ERRORS, "restart"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--port", type=int, default=0, help="Cổng Flask QA, mặc định tự chọn")
    args = parser.parse_args()
    if args.mode == "restart":
        restart(args.output)
    else:
        check(args.mode, args.output, args.suite, port=args.port)
