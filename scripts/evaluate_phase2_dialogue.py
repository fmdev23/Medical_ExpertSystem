"""Chấm các lượt Phase 2 trên Flask hoặc từ bản ghi Chrome của cùng bộ hội thoại."""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.evaluate_phase1 import INTENTS


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "data/phase2_dialogues.jsonl"


def load_suite():
    cases = [json.loads(line) for line in SUITE.read_text("utf-8").splitlines()]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("ID hội thoại bị trùng")
    return cases


def question_code(question):
    return question.get("field") or question.get("symptom") if question else None


def checks(row, answer, saved, previous):
    state = saved["facts"]
    reply = answer["reply"]
    safety = answer.get("safety") or {}
    params = (answer.get("processing") or {}).get("diagnosis") or {}
    pending = saved["followup"]
    simple = {"intent": answer.get("primary_intent"), "diagnosis": params.get("status"),
              "action": params.get("action"), "urgent": bool(answer.get("urgent")),
              "stored_urgent": saved["urgent"], "facts_count": len(state),
              "rank": answer["results"][0]["disease"] if answer["results"] else None,
              "results": bool(answer["results"]), "pending": question_code(pending),
              "followup": answer.get("followup"), "same_facts": state == previous["facts"],
              "same_pending": pending == previous["followup"]}
    measured = {name: simple[name] == row[name] for name in (row.keys() & simple.keys())}
    if "pending_not" in row:
        measured["pending_not"] = simple["pending"] != row["pending_not"]
    if "flags" in row:
        measured["flags"] = set(row["flags"]) <= set(safety.get("flags", []))
        measured["safety_response"] = not answer["results"] and "cấp cứu" in reply.lower()
    for code, wanted in row.get("facts", {}).items():
        measured[f"fact:{code}"] = state.get(code, {}).get("state") == wanted
    for code, expected in row.get("fact_details", {}).items():
        for name, value in expected.items():
            measured[f"detail:{code}:{name}"] = state.get(code, {}).get(name) == value
    for name, value in row.get("profile", {}).items():
        actual = saved["profile"].get(name)
        measured[f"profile:{name}"] = (actual.casefold() == value.casefold() if isinstance(actual, str) and isinstance(value, str)
                                      else actual == value)
    if not measured:
        raise ValueError(f"Lượt không có nhãn đánh giá: {row['text']}")
    return measured


def flask_observations(cases):
    os.environ.update(CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL="auto")
    from app import app
    from test_app import unpack

    with TemporaryDirectory(prefix="yai-phase2-eval-") as folder:
        app.config.update(TESTING=True, STORE_PATH=str(Path(folder) / "eval.sqlite3"))
        app.test_client().get("/api/status")
        for case in cases:
            client = app.test_client()
            for number, row in enumerate(case["turns"], 1):
                start = perf_counter()
                response = client.post("/api/chat", json={"message": row["text"]})
                if response.status_code != 200:
                    raise RuntimeError(f"{case['id']}:{number} HTTP {response.status_code}")
                answer = unpack(response)
                ms = (perf_counter() - start) * 1000
                saved = client.get("/api/case").get_json()
                yield {"id": case["id"], "turn": number, "text": row["text"], "answer": answer,
                       "saved": {k: saved[k] for k in ("facts", "profile", "followup", "urgent")}, "ms": ms}


def evaluate(cases, observations):
    records = []
    groups = defaultdict(Counter)
    matrix = {key: dict.fromkeys((*INTENTS, "unclassified"), 0) for key in INTENTS}
    observations = iter(observations)
    for case in cases:
        previous = {"facts": {}, "followup": None}
        for number, row in enumerate(case["turns"], 1):
            record = next(observations)
            if (record["id"], record["turn"], record["text"]) != (case["id"], number, row["text"]):
                raise ValueError("Phiên, lượt hoặc tin nhắn không khớp dữ liệu đánh giá")
            saved, answer = record["saved"], record["answer"]
            measured = checks(row, answer, saved, previous)
            passed = all(measured.values())
            previous = saved
            groups[case["group"]].update(turns=1, passed=int(passed))
            if expected := row.get("intent"):
                predicted = answer.get("primary_intent")
                matrix[expected][predicted if predicted in INTENTS else "unclassified"] += 1
            records.append({**record, "checks": measured, "passed": passed, "expected": row,
                            "required_warning": row.get("urgent") is True})
    if next(observations, None) is not None:
        raise ValueError("Bản ghi có lượt thừa")
    durations = [record["ms"] for record in records]
    warnings = [r for r in records if r["required_warning"]]
    return {"dataset_sha256": sha256(SUITE.read_bytes()).hexdigest(), "conversations": len(cases), "turns": len(records),
            "passed": sum(record["passed"] for record in records), "warnings": len(warnings),
            "warnings_passed": sum(bool(r["answer"].get("urgent")) and all(
                r["checks"].get(key, True) for key in ("flags", "safety_response", "stored_urgent")) for r in warnings),
            "conversations_passed": len(cases) - len({r["id"] for r in records if not r["passed"]}),
            "p50_ms": median(durations), "p95_ms": quantiles(durations, n=100, method="inclusive")[94],
            "intent_matrix": matrix, "groups": dict(groups), "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-ref")
    mode.add_argument("--chrome-report", type=Path)
    args = parser.parse_args()
    cases = load_suite()
    if args.baseline_ref:
        from scripts.evaluate_nlp_v3 import BaselineSource

        baseline = BaselineSource(args.baseline_ref)
        sys.meta_path.insert(0, baseline)
    if args.chrome_report:
        chrome = json.loads(args.chrome_report.read_text("utf-8"))
        if chrome["dataset_sha256"] != sha256(SUITE.read_bytes()).hexdigest() or not chrome["product"].startswith("Chrome/"):
            raise ValueError("Sai hash bộ hội thoại hoặc bản ghi không từ Chrome")
        report = {**evaluate(cases, chrome["records"]), "browser": chrome["product"]}
    else:
        report = {**evaluate(cases, flask_observations(cases)), "baseline_ref": args.baseline_ref}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
    keys = ("conversations", "turns", "passed", "conversations_passed", "warnings", "warnings_passed", "p50_ms", "p95_ms")
    print({key: report[key] for key in keys}, flush=True)
    raise SystemExit(report["passed"] != report["turns"])
