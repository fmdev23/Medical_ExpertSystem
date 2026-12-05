"""Compare offline Flask with the optional local LM Studio service."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

from scripts.benchmark_nlp_v2 import read_cases


def resource_snapshot():
    output = subprocess.check_output(["powershell", "-NoProfile", "-Command",
        "@(Get-Process | Where-Object ProcessName -Match 'llmster|llm-engine|LM Studio|llama' "
        "| Select-Object Id,ProcessName,CPU,WorkingSet64,PeakWorkingSet64) | ConvertTo-Json -Compress"],
        text=True, encoding="utf-8")
    records = json.loads(output) if output.strip() else []
    return records if isinstance(records, list) else [records]


def summary(rows, elapsed="ms"):
    times = [row[elapsed] for row in rows[1:]] or [rows[0][elapsed]]
    return {"rows": len(rows), "candidate_correct": sum(row["candidate"] == row["expected"] for row in rows),
            "first_ms": rows[0][elapsed], "warm_p50_ms": float(np.percentile(times, 50)),
            "warm_p95_ms": float(np.percentile(times, 95)),
            "timeouts": sum(row.get("reason") in {"language_timeout", "timeout"} for row in rows)}


def main():
    from app import app
    from providers import _complete_local, LocalLanguageUnavailable
    from diagnosis import local_model
    from symptom_ranking import index

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls = [r for r in read_cases()["cases"] if r.get("candidate")]
    cold_start = perf_counter()
    local_model()
    index()
    preload_ms = (perf_counter() - cold_start) * 1000
    rows = {}
    base = {"ALLOW_CLOUD_CHAT": "false", "LMSTUDIO_BASE_URL": "http://127.0.0.1:1234/v1",
            "LMSTUDIO_MODEL": args.model}
    before = resource_snapshot()
    with tempfile.TemporaryDirectory() as folder:
        app.config.update(TESTING=True, STORE_PATH=str(Path(folder) / "sessions.sqlite3"))
        for mode in ("disabled", "lmstudio"):
            rows[mode] = []
            with patch.dict(os.environ, {**base, "CHAT_PROVIDER": mode}):
                for item in controls:
                    with app.test_client() as client:
                        started = perf_counter()
                        response = client.post("/api/chat", json={"message": item["text"]})
                        ms = (perf_counter() - started) * 1000
                        if response.status_code != 200 or not response.mimetype.startswith("text/event-stream"):
                            raise RuntimeError(f"Unexpected Flask response for {item['id']}")
                        payload = json.loads(response.get_data(as_text=True).split("\n", 1)[0][6:])
                        understood = payload["processing"]["understanding"]
                        rows[mode].append({"id": item["id"], "expected": item["candidate"],
                                           "candidate": (payload["pending_question"] or {}).get("symptom"),
                                           "facts": list(payload["facts"]), "reason": understood.get("reason"),
                                           "provider": understood.get("provider"), "ms": ms})
    direct = []
    with patch.dict(os.environ, {**base, "CHAT_PROVIDER": "lmstudio"}):
        for item in controls:
            started = perf_counter()
            try:
                parsed = _complete_local({"current_message": item["text"]}, timeout=12)
                status = "ready"
                reason = None
            except LocalLanguageUnavailable as error:
                parsed, status, reason = {"suggestions": []}, "unavailable", str(error)
            except (OSError, KeyError, ValueError, TypeError) as error:
                parsed, status = {"suggestions": []}, "unavailable"
                reason = "timeout" if isinstance(getattr(error, "reason", error), TimeoutError) else type(error).__name__
            ms = (perf_counter() - started) * 1000
            options = parsed["suggestions"]
            direct.append({"id": item["id"], "candidate": options[0]["code"] if options else None,
                           "expected": item["candidate"], "json_valid": status == "ready",
                           "reason": reason, "ms": ms})
    after = resource_snapshot()
    result = {"time_utc": datetime.now(timezone.utc).isoformat(), "model": args.model,
              "scope": "Five engineered ambiguity examples, one from challenge. Local service only.",
              "flask_model_and_index_preload_ms": preload_ms, "direct_budget_seconds": 12,
              "app": {mode: {**summary(data), "records": data} for mode, data in rows.items()},
              "direct": {**summary(direct), "valid_json": sum(r["json_valid"] for r in direct), "records": direct},
              "resources_before": before, "resources_after": after}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: {m: {n: v for n, v in a.items() if n != "records"} for m, a in result[k].items()}
                      if k == "app" else {n: v for n, v in result[k].items() if n != "records"} for k in ("app", "direct")}))


if __name__ == "__main__":
    main()
