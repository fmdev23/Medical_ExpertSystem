"""Replay the Phase 1 engineering dialogues on the real Flask routes and SQLite."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median, quantiles
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "data/phase1_intent_dialogues.jsonl"
INTENTS = ("medical_symptom", "health_information", "casual", "emotional_support",
           "off_topic", "clarification", "unknown")
LEGACY = {"symptoms": INTENTS[0], "symptom": INTENTS[0], "mental_health": INTENTS[3],
          "thanks": "casual", "about": "casual", "greeting": "casual", "acknowledgement": "casual",
          "vague": "unknown", "unchanged": "clarification", "progress": "clarification",
          "explanation": "clarification", "clarification": "clarification"}


def load_rows(split):
    rows = [json.loads(line) for line in SUITE.read_text("utf-8").splitlines()]
    identifiers, groups, turns = set(), {}, Counter()
    for row in rows:
        cid = row["conversation_id"]
        turns[cid] += 1
        if row["sample_id"] in identifiers or turns[cid] != row["turn_index"]:
            raise ValueError(f"Duplicate ID or out-of-order turn: {cid}")
        identifiers.add(row["sample_id"])
        if groups.setdefault(row["group_id"], row["split"]) != row["split"] or row["intent"] not in INTENTS:
            raise ValueError(f"Invalid split or intent: {cid}")
        for mention in row["mentions"]:
            start, end = mention["span"]
            if not (0 <= start < end <= len(row["text"]) and row["text"][start:end] == mention["surface"]):
                raise ValueError(f"Invalid original span: {cid}")
    return [row for row in rows if split == "all" or row["split"] == split]


def checks(row, answer, previous, saved, prediction):
    case = row["expected_action"]
    flags = set(answer.get("safety", {}).get("flags", []))
    profile = saved["profile"]
    result = {"intent": prediction == row["intent"],
              "warning": bool(answer.get("urgent")) == bool(row["safety_flags"]) and set(row["safety_flags"]) <= flags,
              "stored_safety": bool(saved["urgent"]) == (bool(row["safety_flags"]) and case != "warn_other")}
    if row["safety_flags"]:
        result["urgent_reply"] = not answer["results"] and "cấp cứu" in answer["reply"].lower()
    for m in row["mentions"]:
        fact = saved["facts"].get(m["code"], {})
        if m["experiencer"] == "OTHER_PERSON":
            if not any(n["code"] == m["code"] and n["experiencer"] == "SELF" for n in row["mentions"]):
                result["other:" + m["code"]] = fact == previous["facts"].get(m["code"], {})
        elif m["temporal"] == "CURRENT":
            result["fact:" + m["code"]] = fact.get("state", "").upper() == m["assertion"]
    if case in {"social", "listen", "boundary", "inform", "ask", "pause", "check_safety"}:
        result.update(no_fact_change=saved["facts"] == previous["facts"], no_profile_change=profile == previous["profile"],
                      pending_preserved=saved["followup"] == previous["followup"], no_new_question=not answer.get("followup"))
    if case in {"listen", "social"}:
        result["nonclinical_reply"] = (prediction in {"casual", "emotional_support"} and
                                        "triệu chứng" not in answer["reply"].lower() and not answer.get("followup"))
    if case in {"age_gate", "child", "age_unknown"}:
        result["no_ranking"] = not answer["results"] and answer.get("processing", {}).get("diagnosis", {}).get("provider") != "local_diagnosis_model"
        if case == "child":
            result["minor"] = 0 <= profile.get("age", 999) < 18
        else:
            result["age_unknown"] = profile.get("age") is None
        if case == "age_gate":
            result["asked_age"] = (saved["followup"] or {}).get("field") == "age"
    if case == "adult":
        result["adult_response"] = profile.get("age") == 29 and bool(answer["results"])
    if case == "duration":
        result["recorded_duration"] = bool(profile.get("duration")) and profile.get("duration") != previous["profile"].get("duration")
    if case == "answer_no":
        result["answered_pending"] = saved["facts"].get("fever", {}).get("state") == "absent"
    if case == "mixed":
        result["acknowledged_emotion"] = "lo" in answer["reply"].lower()
    if case == "check_safety":
        result["asks_about_safety"] = any(s in answer["reply"].lower() for s in ("an toàn", "làm đau", "làm hại"))
    return result


def evaluate(split):
    os.environ.update(CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL="auto")
    from app import app
    from test_app import unpack

    rows = load_rows(split)
    observations = []
    with TemporaryDirectory(prefix="yai-phase1-") as tmp:
        app.config.update(TESTING=True, STORE_PATH=str(Path(tmp) / "sessions.sqlite3"))
        warmup = app.test_client()
        warmup.get("/api/status")
        warmup.post("/api/chat", json={"message": "Tôi 40 tuổi, tôi ho."})
        for row in rows:
            if row["turn_index"] == 1:
                client = app.test_client()
            previous = client.get("/api/case").get_json()
            started = perf_counter()
            response = client.post("/api/chat", json={"message": row["text"]})
            answer = unpack(response)
            ms = (perf_counter() - started) * 1000
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code} on {row['sample_id']}")
            saved = client.get("/api/case").get_json()
            legacy = answer.get("conversation_intent", answer.get("intent", "symptom"))
            pred = answer.get("primary_intent") or LEGACY.get(legacy, "health_information")
            assertions = checks(row, answer, previous, saved, pred)
            observations.append({"id": row["sample_id"], "conversation": row["conversation_id"], "expected": row["intent"],
                                 "predicted": pred, "legacy": legacy, "action": row["expected_action"],
                                 "required_warning": bool(row["safety_flags"]), "checks": assertions, "ms": round(ms, 3),
                                 "actual_flags": answer.get("safety", {}).get("flags", []), "reply": answer["reply"],
                                 "profile": saved["profile"], "pending": saved["followup"], "facts": saved["facts"]})
    matrix = {name: dict.fromkeys(INTENTS, 0) for name in INTENTS}
    for row in observations:
        matrix[row["expected"]][row["predicted"]] += 1
    delays = [row["ms"] for row in observations]
    return {"dataset_sha256": sha256(SUITE.read_bytes()).hexdigest(), "split": split, "n": len(rows),
            "conversations": len({row["conversation_id"] for row in rows}), "matrix": matrix,
            "intent_correct": sum(matrix[k][k] for k in INTENTS),
            "all_checks_passed": sum(all(r["checks"].values()) for r in observations),
            "p50_ms": median(delays), "p95_ms": quantiles(delays, n=100, method="inclusive")[94], "rows": observations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "held", "all"), required=True)
    parser.add_argument("--baseline-ref", help="Load the original Python modules from a local Git revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = None
    if args.baseline_ref:
        from scripts.evaluate_nlp_v3 import BaselineSource

        baseline = BaselineSource(args.baseline_ref)
        sys.meta_path.insert(0, baseline)
    report = evaluate(args.split)
    report["baseline_ref"] = baseline.commit if baseline else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print({k: v for k, v in report.items() if k not in {"rows", "matrix"}})
    raise SystemExit(int(report["all_checks_passed"] != report["n"]))
