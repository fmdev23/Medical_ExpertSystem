"""Chạy Flask qua HTTP loopback, khởi động lại và so hồ sơ bằng cookie của từng tab."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import HTTPCookieProcessor, Request, build_opener

from scripts.evaluate_phase2_1_1 import load_suite


SERVER = """from app import app
import sys
from werkzeug.serving import make_server
app.testing = True
server = make_server('127.0.0.1', int(sys.argv[1]), app)
print(server.server_port, flush=True)
server.serve_forever()
"""


@contextmanager
def serve(port, env, folder, attempt):
    log = folder / f"server-{attempt}.log"
    with log.open("wb") as stream:
        with subprocess.Popen([sys.executable, "-B", "-c", SERVER, str(port)], env=env,
                              stdout=stream, stderr=stream) as process:
            try:
                deadline = monotonic() + 15
                while process.poll() is None and monotonic() < deadline:
                    first = log.read_bytes().partition(b"\n")[0].strip()
                    if first.isdigit():
                        yield int(first)
                        return
                    sleep(.05)
                raise RuntimeError("Flask kiểm thử không mở được cổng loopback")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()


def session(port):
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    tab = secrets.token_hex(16)

    def request(path, body=None):
        payload = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"X-YAI-Tab": tab, "Content-Type": "application/json"}
        with opener.open(Request(f"http://127.0.0.1:{port}" + path, data=payload, headers=headers), timeout=10) as reply:
            assert reply.status == 200
            if reply.headers.get_content_type() == "text/event-stream":
                events = [json.loads(block[6:]) for block in reply.read().decode().split("\n\n") if block.startswith("data: ")]
                assert [event.get("type") for event in events] == ["meta", "text", "done"]
                return {**events[0], "results": events[2]["results"]}
            return json.load(reply)

    return request


def verify(cases, folder, *, paused_case=None):
    env = dict(os.environ, APP_ENV="development", SECRET_KEY=secrets.token_hex(32), CHAT_PROVIDER="disabled",
               ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL="auto", YAI_STORE_PATH=str(folder / "restart.sqlite3"))
    tabs = []
    with serve(0, env, folder, 1) as port:
        for case in cases:
            request = session(port)
            assert request("/api/case")["turn"] == 0
            for index, row in enumerate(case["turns"], 1):
                answer = request("/api/chat", {"message": row["text"]})
                saved = request("/api/case")
                assert saved["turn"] == index, (case["id"], index)
                assert (answer["facts"], answer["results"], answer["pending_question"], answer["safety"]) == (
                    saved["facts"], saved["results"], saved["followup"], saved["safety"]), (case["id"], index)
                assert answer.get("dialogue") == saved.get("dialogue"), (case["id"], index)
            tabs.append((case["id"], request, saved))
    with serve(port, env, folder, 2):
        for case_id, request, saved in tabs:
            assert request("/api/case") == saved, case_id
        tabs[0][1]("/api/reset", {})
        assert tabs[0][1]("/api/case")["turn"] == 0
        for case_id, request, saved in tabs[1:]:
            assert request("/api/case") == saved, case_id
        if paused_case:
            _, request, saved = next(tab for tab in tabs[1:] if tab[0] == paused_case)
            assert saved["dialogue"]["pending_paused"]
            answer = request("/api/chat", {"message": "Có."})
            current = request("/api/case")
            assert (answer["facts"], current["profile"], answer["pending_question"]) == (
                saved["facts"], saved["profile"], saved["followup"])
            assert answer["dialogue"] == current["dialogue"] == {"action": "confirm_reference", "pending_paused": True}
    return {"restored_sessions": [case_id for case_id, _, _ in tabs], "queries_reconciled": sum(
        len(case["turns"]) for case in cases), "reset_isolated": True, "same_secret_on_restart": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--suite", type=Path)
    source.add_argument("--phase3-data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check-paused-case", help="Phiên thứ hai trở đi nhận câu đáp ngắn sau khi khởi động lại")
    args = parser.parse_args()
    if args.phase3_data:
        from scripts.evaluate_phase3 import load_turns, verify_benchmark_lock

        verify_benchmark_lock(args.phase3_data, required=True)
        suite = [{"id": case, "turns": turns} for case, turns in load_turns(args.phase3_data, "all").items()]
        digest = sha256(args.phase3_data.read_bytes()).hexdigest()
    else:
        suite, digest = load_suite(args.suite)
    with TemporaryDirectory(prefix="yai-release-restart-") as folder:
        result = {"dataset_sha256": digest, **verify(suite, Path(folder), paused_case=args.check_paused_case)}
        if args.check_paused_case:
            result["paused_case_checked_after_restart"] = args.check_paused_case
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(result)
