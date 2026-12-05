"""Khởi động Flask qua HTTP loopback cùng một kịch bản provider có kiểm soát."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

from flask import Flask, jsonify
from werkzeug.serving import make_server


def malformed_fixture():
    api = Flask("malformed_lmstudio")
    api.add_url_rule("/api/v1/models", "models", lambda: jsonify(
        models=[{"type": "llm", "loaded_instances": [{"id": "invalid-phase2"}]}]))
    api.add_url_rule("/v1/chat/completions", "broken", lambda: jsonify(
        choices=[{"finish_reason": "stop", "message": {"content": "not valid JSON"}}]), methods=["POST"])
    return api


def background(stack, application):
    server = stack.enter_context(make_server("127.0.0.1", 0, application, threaded=True))
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    stack.callback(worker.join)
    stack.callback(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "unavailable", "malformed", "live"))
    parser.add_argument("--port", type=int, default=1234)
    parser.add_argument("--model", default="yai-v3-qwen")
    args = parser.parse_args()
    started = perf_counter()
    with ExitStack() as stack:
        if args.mode == "unavailable":
            reserved = stack.enter_context(socket.socket())
            reserved.bind(("127.0.0.1", 0))
            upstream = f"http://127.0.0.1:{reserved.getsockname()[1]}"
        elif args.mode == "malformed":
            upstream = background(stack, malformed_fixture())
        else:
            upstream = f"http://127.0.0.1:{args.port}"
        directory = Path(stack.enter_context(TemporaryDirectory(prefix="yai-v3-provider-")))
        os.environ.update(
            CHAT_PROVIDER="disabled" if args.mode == "offline" else "lmstudio",
            ALLOW_CLOUD_CHAT="false", LMSTUDIO_BASE_URL=upstream + "/v1",
            LMSTUDIO_MODEL=args.model if args.mode == "live" else "invalid-phase2",
            APP_ENV="development", YAI_STORE_PATH=str(directory / "sessions.sqlite3"), DIAGNOSIS_MODEL="auto",
        )
        from app import app
        from diagnosis import local_model
        from symptom_ranking import index

        checkpoint = local_model()
        index()
        base = background(stack, app)
        print(json.dumps({"base": base, "testing": app.testing, "upstream": upstream, "mode": args.mode,
                          "disease_model": checkpoint["model"] if checkpoint else None,
                          "server_ready_ms": 1000 * (perf_counter() - started)}), flush=True)
        sys.stdin.read()


if __name__ == "__main__":
    main()
