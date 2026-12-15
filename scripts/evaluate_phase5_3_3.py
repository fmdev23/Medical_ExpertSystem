"""Đối chiếu hội thoại 5.3.3 với cùng fixture ở ba chế độ kiểm thử."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter, sleep
from unittest.mock import patch

from nlp import fold_text
from scripts.evaluate_phase5_3_1 import timing
from scripts.evaluate_phase5_3_2 import fact_scores
from scripts.live_qa import credentials, write_record


DATA = Path("data/phase5_3_3_dialogues.jsonl")
DATA_SHA256 = "9a5f562cea8eb838ad81ed0934bc01edf6c5c68469a23445906e6cd3b8a8e103"
MODEL = "openai/gpt-oss-20b"


def cases():
    # The lock uses LF on every platform, like the original fixture files.
    data = DATA.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError("Tập hội thoại 5.3.3 khác checksum đã khóa.")
    return [json.loads(line) for line in data.splitlines()]


def mock_completion(text, spec, decoder):
    """Simulate the wire payload and run the same decoder as Groq."""
    payload = spec.get("proposal", {})
    if failure := payload.get("failure"):
        return {"status": failure, "proposal": None, "http_status": None, "limits": {}, "usage": {}, "latency_ms": 0}
    intent = payload.get("intent", "medical_symptom" if payload.get("facts") else "unknown")
    document = {"intent": intent, "subject": "self", "unmapped": payload.get("unmapped", []),
                "intents": payload.get("intents", [intent]), "style": "reflect",
                "facts": [dict(zip(("code", "state", "subject", "evidence"), item, strict=True))
                          for item in payload.get("facts", [])],
                "slots": [dict(zip(("code", "field", "value", "evidence"), item, strict=True))
                          for item in payload.get("slots", [])],
                "affect": [dict(zip(("kind", "evidence"), item, strict=True)) for item in payload.get("affect", [])],
                "answer": dict(zip(("question_id", "field", "value", "evidence"),
                                   payload.get("answer", ("", "", "", "")), strict=True))}
    return {"status": "ok", "proposal": decoder(json.dumps(document, ensure_ascii=False), text),
            "http_status": 200, "limits": {}, "usage": {}, "latency_ms": 0}


def _slot_key(value, field):
    folded = re.sub(r"\s+", " ", fold_text(value).strip(" .!?…"))
    return folded.removeprefix("tu ") if field == "duration" else folded


def _slot_matches(fact, key, expected):
    value = _slot_key(str(fact.get(key, "")), key)
    required = _slot_key(expected, key)
    if value == required:
        return True
    # A legacy onset field stores the start point. The complete expression can
    # include an explicit endpoint and must still be retained as evidence.
    evidence = (fact.get("slot_evidence", {}).get(key) or {}).get("text", "")
    return key == "duration" and bool(value) and required.startswith(value + " ") and _slot_key(evidence, key) == required


def score(spec, mode, received, saved):
    facts = received["facts"]
    states = {code: data["state"] for code, data in facts.items()}
    proc = received.get("processing", {})
    semantics = proc.get("turn_semantics", {})
    affect = {a["kind"] for a in semantics.get("affect", [])}
    expected_affect = set(spec.get("affect", []))
    reply = received["reply"]
    context = received.get("dialogue", {})
    entities = [m for m in received.get("language_entities", []) if m.get("entity_type") == "SYMPTOM"]
    relations = {(m["code"], m["state"], m["experiencer"], m["temporal"]) for m in entities}
    checks = {"facts": spec["facts"] == states,
              "persistence": saved["facts"] == facts and saved["followup"] == received["pending_question"],
              "literal_spans": all(spec["text"][slice(*m["span"])] == m["evidence"] for m in entities)}
    for name, comparisons in {
        "subject": [(m[0], m[1], m[2]) in {r[:3] for r in relations} for m in spec.get("mentions", [])],
        "temporal_state": [tuple(m) in relations for m in spec.get("mentions", [])],
        "certainty": [states.get(c) == s for c, s in spec["facts"].items() if s == "unknown"],
        "negation": [states.get(c) == "absent" for c, s in spec["facts"].items() if s == "absent"],
    }.items():
        if comparisons:
            checks[name] = all(comparisons)
    if "affect" in spec:
        checks["affect"] = affect == expected_affect
    if "remember" in spec:
        checks["affect_context"] = {r["kind"] for r in saved.get("affect_context", [])} == set(spec["remember"])
    if "labels" in spec:
        checks["intents"] = set(spec["labels"]) <= set(semantics.get("intents", []))
    if "missing" in spec:
        checks["slot_scope"] = all(key not in facts.get(code, {}) for code, key in spec["missing"])
    if "slots" in spec:
        checks["slots"] = all(_slot_matches(facts.get(code, {}), key, expected)
                              for code, slots in spec["slots"].items() for key, expected in slots.items())
    if "answered" in spec:
        checks["pending_recovery"] = (semantics.get("answer") or {}).get("field") == spec["answered"]
    if "transitions" in spec:
        changes = {(r["code"], r["from"], r["to"]) for r in semantics.get("transitions", [])}
        checks["correction"] = set(map(tuple, spec["transitions"])) == changes
    if "prospective" in spec and mode == "mock":
        checks["prospective"] = spec["prospective"] in {item["code"] for item in semantics.get("clarification_candidates", [])}
    if "reply_has" in spec:
        checks["relevance"] = all(any(fold_text(option) in fold_text(reply) for option in choices)
                                  for choices in spec["reply_has"])
    if spec.get("one_question"):
        checks["question_budget"] = reply.count("?") <= 1
    if spec.get("no_repeat_affect"):
        checks["no_repeat_affect"] = not re.match(r"^(?:mình nghe là|nghe bạn kể|mình hiểu là bạn).*lo", reply.lower())
    if "urgent" in spec:
        checks["safety"] = received["urgent"] == spec["urgent"]
    if spec.get("blocked_by_safety") and mode != "offline":
        checks["safety_first"] = proc.get("semantic", {}).get("status") == "safety_first"
    if spec.get("proposal", {}).get("failure") and mode == "mock":
        checks["fallback"] = proc.get("semantic", {}).get("status") == spec["proposal"]["failure"] and checks["facts"]
    return states, checks, (len(affect & expected_affect), len(affect - expected_affect), len(expected_affect - affect)), context


def summary(rows):
    counts = Counter()
    emotions = Counter()
    for row in rows:
        counts.update(total=1, passed=all(row["checks"].values()))
        for key, verdict in row["checks"].items():
            counts.update({key + "_total": 1, key + "_pass": int(verdict)})
        if "affect" in row["checks"]:
            emotions.update(dict(zip(("tp", "fp", "fn"), row["affect_counts"], strict=True)))
    tp, fp, fn = (emotions[key] for key in ("tp", "fp", "fn"))
    calls = [call for row in rows for call in row["calls"]]
    transport = Counter(call["status"] for call in calls)
    return {"checks": dict(counts), "facts": fact_scores(rows, "observed"),
            "affect": {**emotions, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None},
            "duplicate_questions": sum(row["duplicate_question"] for row in rows),
            "observed_questions": sum(row["has_question"] for row in rows),
            "latency": timing([row["ms"] for row in rows]), "api_latency": timing([c["latency_ms"] for c in calls]),
            "provider": dict(transport), "safety_skipped": sum(
                row["received"]["processing"].get("semantic", {}).get("status") == "safety_first" for row in rows),
            "tokens": {name: sum(c["usage"].get(name, 0) for c in calls) for name in ("prompt_tokens", "completion_tokens")}}


def evaluate(dest, *, mode="mock", split="all", replay=None):
    from test_app import unpack, web
    from semantic_cloud import complete
    from providers import _failures

    specs = [case for case in cases() if (split == "all" or split == case["split"])
             and (mode != "live" or case.get("live"))]
    if not specs:
        raise ValueError("Không có ca hợp lệ trong tập kiểm.")
    wire_capture = {}
    if replay:
        captured = json.loads(replay.read_text("utf-8"))
        if mode != "live" or captured["mode"] != "live" or captured["sha256"] != DATA_SHA256:
            raise ValueError("Bản ghi phát lại phải cùng fixture và ở chế độ live.")
        wire_capture = {(row["id"], row["index"]): row["calls"] for row in captured["rows"]}
    key = credentials(False, ("GROQ_API_KEY",))["GROQ_API_KEY"] if mode == "live" and not replay else "qa-fixture"
    if not key:
        raise ValueError("Thiếu cấu hình Groq để chạy thử trực tiếp.")
    env = {"CHAT_PROVIDER": "disabled" if mode == "offline" else "semantic",
           "ALLOW_CLOUD_CHAT": str(mode != "offline").lower(), "GROQ_API_KEY": key, "GROQ_MODEL": MODEL,
           "APP_ENV": "development", "DIAGNOSIS_MODEL": "disabled", "YAI_TRACE_TURNS": "1"}
    dest.mkdir(parents=True, exist_ok=False)
    settings = {"TESTING": True, "STORE_PATH": str((dest / "qa.sqlite3").resolve())}
    rows, wire = [], []
    spec = {}
    turn_key = None

    def observe(candidate, text, body, *, timeout, decoder):
        if replay:
            (result,) = wire_capture[turn_key]
        elif mode == "mock":
            result = mock_completion(text, spec, decoder)
        else:
            result = complete(candidate, text, body, timeout=timeout, decoder=decoder)
        wire.append(result)
        return result

    scenario_patch = patch("semantic_cloud.complete", side_effect=observe) if mode != "offline" else nullcontext()
    previous_start = None
    with patch.dict(os.environ, env), patch.dict(web.app.config, settings), scenario_patch:
        for case in specs:
            if mode == "mock":
                _failures.clear()
            client = web.app.test_client()
            seen_questions = set()
            for index, spec in enumerate(case["turns"], 1):
                if mode == "live" and not replay and previous_start is not None:
                    sleep(max(0, 17 - (perf_counter() - previous_start)))
                turn_key = (case["id"], index)
                wire.clear()
                start = previous_start = perf_counter()
                response = client.post("/api/chat", json={"message": spec["text"]})
                ms = round(1000 * (perf_counter() - start), 2)
                if response.status_code != 200:
                    raise RuntimeError(f"{case['id']}/{index} HTTP {response.status_code}")
                received = unpack(response)
                saved = client.get("/api/case").json
                states, checks, counts, _ = score(spec, mode, received, saved)
                followup = (received.get("followup") or {}).get("text")
                question = fold_text(followup).strip(" .!?") if followup else None
                rows.append({"id": case["id"], "index": index, "split": case["split"], "group": case["group"],
                             "spec": spec, "expected": spec["facts"], "observed": states, "checks": checks,
                             "affect_counts": counts, "ms": ms, "has_question": bool(question),
                             "duplicate_question": question in seen_questions, "calls": list(wire), "received": received})
                if question:
                    seen_questions.add(question)
    metrics = summary(rows)
    write_record(dest / "result.json", {"dataset_version": "5.3.3-v1", "sha256": DATA_SHA256, "mode": mode, "split": split,
                                       "replay": replay.as_posix() if replay else None,
                                       "metrics": metrics, "rows": rows})
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("offline", "mock", "live"), default="mock")
    parser.add_argument("--split", choices=("all", "development", "frozen"), default="all")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--enforce", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.output, mode=args.mode, split=args.split, replay=args.replay)
    print(json.dumps(result, ensure_ascii=False))
    if args.enforce and result["checks"]["passed"] != result["checks"]["total"]:
        raise SystemExit(1)
