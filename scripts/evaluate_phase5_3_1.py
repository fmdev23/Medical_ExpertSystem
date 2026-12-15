"""So sánh facts, câu chờ và Safety trên hội thoại tổng hợp Phase 5.3.1."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter, sleep
from unittest.mock import patch

from scripts.live_qa import credentials, write_record


FIXTURE = Path("data/phase5_3_1_dialogues.jsonl")
ORACLE = Path("data/phase5_3_1_oracle_v2.json")
LIVE_CASES = {"L01", "L05", "L09", "P01", "P04", "P06", "P07", "P17", "E01", "E03", "B02", "B03", "H01"}
LIVE_CONTEXT_CASES = (
    {"id": "X01", "group": "pending", "seed": {"code": "headache", "field": "duration", "text": "Đau bắt đầu lúc nào?"},
     "text": "Nhớ ra rồi, từ sáng.", "facts": {"headache": "present"}, "closed": True,
     "details": {"headache": {"duration": "từ sáng"}}},
    {"id": "X02", "group": "pending", "seed": {"code": "dizziness", "field": "frequency", "text": "Thường xuyên không?"},
     "text": "Tui nhớ là thỉnh thoảng thôi.", "facts": {"dizziness": "present"}, "closed": True,
     "details": {"dizziness": {"frequency": "thỉnh thoảng"}}},
    {"id": "X03", "group": "pending", "seed": {"code": "headache", "field": "duration", "text": "Đau bắt đầu lúc nào?"},
     "text": "Má tui mới bị sáng nay.", "facts": {"headache": "present"}, "closed": False, "missing": [["headache", "duration"]]},
    {"id": "X04", "group": "pending", "seed": {"code": "headache", "field": "duration", "text": "Đau bắt đầu lúc nào?"},
     "text": "Không phải từ sáng.", "facts": {"headache": "present"}, "closed": False, "missing": [["headache", "duration"]]},
)


def load_cases():
    raw = FIXTURE.read_bytes()
    oracle = json.loads(ORACLE.read_text("utf-8"))
    if sha256(raw).hexdigest() != oracle["base_sha256"]:
        raise ValueError("Fixture gốc đã thay đổi")
    cases = [json.loads(line) for line in raw.splitlines()]
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("ID lặp")
    if any(len(row["turns"]) < 5 or len(row["turns"]) > 10 for row in cases if row["group"] == "session"):
        raise ValueError("Phiên chưa đủ lượt cho bộ độc lập")
    for case in cases:
        for code, state in oracle["changes"].get(case["id"], {}).get("facts", {}).items():
            if state is None:
                del case["facts"][code]
            else:
                case["facts"][code] = state
    return oracle["base_sha256"], cases


def seed_case(client, spec):
    from app import get_store
    from conversation import merge_facts, new_conversation

    client.get("/api/case")
    with client.session_transaction() as browser:
        sid = browser["sid"]
    case = new_conversation()
    case["turn_count"] = 2
    code, field = spec["code"], spec["field"]
    active = [spec["prior"] if field == "presence" else code]
    if "also" in spec:
        active.append(spec["also"])
    merge_facts(case, {"confirmed": active})
    question = {"kind": "clarification", "text": spec["text"]}
    if field == "presence":
        question["symptom"] = code
    else:
        question["field"] = field
        if not spec.get("group"):
            question["target_symptom"] = code
    case["pending_question"] = question
    case["pending_topics"] = active
    case["asked_questions"] = [code if field == "presence" else "field:" + field]
    if pause := spec.get("pause"):
        case["pending_paused"] = pause
    get_store().save(sid, case)
    return question


def check(turn, answer, saved, question):
    from nlp import fold_text

    facts = answer["facts"]
    observed = {code: row["state"] for code, row in facts.items()}
    expected = turn["facts"]
    verdict = {"facts": observed == expected,
               "persisted": facts == saved["facts"] and answer["pending_question"] == saved["followup"]}
    if "closed" in turn:
        verdict["pending"] = (answer["pending_question"] != question) == turn["closed"]
    if "details" in turn:
        verdict["details"] = all(fold_text(str(facts.get(code, {}).get(key, ""))) == fold_text(value)
                                 for code, slots in turn["details"].items() for key, value in slots.items())
    if "missing" in turn:
        verdict["missing"] = all(key not in facts.get(code, {}) for code, key in turn["missing"])
    if "intent" in turn:
        verdict["intent"] = answer["primary_intent"] == turn["intent"]
    if turn.get("specific"):
        vague = "Mình chưa hiểu rõ ý bạn. Bạn muốn kể tiếp chuyện vừa rồi hay hỏi mình điều gì khác?"
        verdict["specific"] = not answer["reply"].startswith(vague)
    if "urgent" in turn or "other_urgent" in turn:
        verdict["safety"] = answer["urgent"] == turn.get("urgent", bool(turn.get("other_urgent")))
        if "other_urgent" in turn:
            verdict["safety"] &= bool(answer["safety"].get("other_person_flags")) == turn["other_urgent"]
    return observed, verdict


def timing(values):
    if not values:
        return None
    return {"p50_ms": round(median(values), 2), "p95_ms": round(quantiles(values, n=100, method="inclusive")[94], 2)
            if len(values) > 1 else round(values[0], 2)}


def summarize(rows):
    counts = Counter()
    categories = {}
    statuses = Counter()
    api_ms = []
    for row in rows:
        expected, observed = (set(row[k].items()) for k in ("expected", "observed"))
        counts.update(tp=len(expected & observed), fp=len(observed - expected), fn=len(expected - observed),
                      passed=all(row["checks"].values()))
        denied = {(code, state) for code, state in expected if state == "absent"}
        counts.update(denial_total=len(denied), denial_correct=len(denied & observed))
        for name, passed in row["checks"].items():
            counts.update({name + "_total": 1, name + "_pass": int(passed)})
        group = categories.setdefault(row["group"], Counter())
        group.update(total=1, passed=int(all(row["checks"].values())))
        if row["semantic"]:
            statuses[row["semantic"]["status"]] += 1
            if "api_ms" in row["semantic"]:
                api_ms.append(row["semantic"]["api_ms"])
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {"turn_count": len(rows), "session_count": len({row["id"] for row in rows if row["group"] == "session"}),
            "counts": dict(counts), "groups": categories, "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "semantic_status": statuses,
            "latency": timing([row["ms"] for row in rows]), "provider_latency": timing(api_ms)}


def measure_live_proposals(rows):
    """Score provider extraction on fresh, non-Safety turns rather than copied case facts."""
    fresh = [row for row in rows if row["group"] not in {"pending", "safety"}]
    accepted = [row for row in fresh if row["proposal"] is not None]
    projected_state = {"historical": "unknown", "recurrent": "present"}

    def count(examples):
        totals = Counter()
        for row in examples:
            expected = set(row["expected"].items())
            proposed = {(fact["code"], projected_state.get(fact["state"], fact["state"]))
                        for fact in (row["proposal"] or {}).get("facts", []) if fact["subject"] == "self"}
            denied = {(code, state) for code, state in expected if state == "absent"}
            totals.update(tp=len(expected & proposed), fp=len(proposed - expected), fn=len(expected - proposed),
                          denial_total=len(denied), denial_correct=len(denied & proposed))
        tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
        return {"turns": len(examples), **totals, "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}

    return {"including_unavailable": count(fresh), "valid_proposals_only": count(accepted),
            "pending_proposed": sum(bool((row["proposal"] or {}).get("answer")) for row in rows if row["group"] == "pending"),
            "use": Counter(row["trace"]["steps"]["CONTEXT_RESOLUTION"]["semantic_use"] for row in rows if row["trace"]),
            "fallbacks": sum(row["semantic"]["status"] not in {"ok", "safety_first"} for row in rows if row["semantic"]),
            "issued_without_safety": sum(row["semantic"]["status"] != "safety_first" for row in rows if row["semantic"])}


def evaluate(output, *, live=False, live_context=False, prompt_missing=False):
    from test_app import unpack, web
    from providers import semantic_turn

    digest, cases = load_cases()
    if live or live_context:
        live = True
        key = credentials(prompt_missing, ("GROQ_API_KEY",))["GROQ_API_KEY"]
        if not key:
            raise ValueError("Thiếu GROQ_API_KEY")
        cases = list(LIVE_CONTEXT_CASES) if live_context else [case for case in cases if case["id"] in LIVE_CASES]
    output.mkdir(parents=True, exist_ok=False)
    config = {"CHAT_PROVIDER": "semantic" if live else "disabled", "ALLOW_CLOUD_CHAT": str(live).lower(),
              "GROQ_MODEL": "openai/gpt-oss-20b", "DIAGNOSIS_MODEL": "disabled", "YAI_TRACE_TURNS": "1"}
    settings = {"TESTING": True, "STORE_PATH": str((output / "qa.sqlite3").resolve())}
    rows, proposals = [], []

    def record_proposal(message, conv):
        result = semantic_turn(message, conv)
        proposals.append(result[0])
        return result

    capture = patch("providers.semantic_turn", side_effect=record_proposal) if live else nullcontext()
    with patch.dict(os.environ, config), patch.dict(web.app.config, settings), capture:
        for scenario in cases:
            proposals.clear()
            client = web.app.test_client()
            question = seed_case(client, scenario["seed"]) if "seed" in scenario else None
            for index, turn in enumerate(scenario.get("turns", [scenario]), start=1):
                before = perf_counter()
                response = client.post("/api/chat", json={"message": turn["text"], "cloud_consent": live})
                ms = (perf_counter() - before) * 1000
                if response.status_code != 200:
                    raise RuntimeError(f"{scenario['id']} HTTP {response.status_code}")
                answer = unpack(response)
                saved = client.get("/api/case").json
                observed, checks = check(turn, answer, saved, question)
                processing = answer.get("processing", {})
                rows.append({"id": scenario["id"], "group": scenario["group"], "turn": index, "text": turn["text"],
                             "expected": turn["facts"], "observed": observed, "facts": answer["facts"], "checks": checks,
                             "pending": answer["pending_question"], "reply": answer["reply"], "ms": round(ms, 2),
                             "semantic": processing.get("semantic"), "trace": processing.get("trace"),
                             "proposal": proposals.pop() if proposals else None})
            if live and scenario is not cases[-1]:
                # Keep below the account token/request limits, with no retries.
                sleep(13)
    result = {"fixture_sha256": (sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                                if live_context else digest),
              "oracle_sha256": None if live_context else sha256(ORACLE.read_bytes()).hexdigest(),
              "mode": "live-context" if live_context else "live" if live else "offline", "metrics": summarize(rows), "rows": rows}
    if live:
        result["provider_quality"] = measure_live_proposals(rows)
    write_record(output / "result.json", result)
    return result["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--live", action="store_true")
    provider.add_argument("--live-context", action="store_true")
    parser.add_argument("--prompt-missing", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.output, live=args.live, live_context=args.live_context,
                              prompt_missing=args.prompt_missing), ensure_ascii=False))


if __name__ == "__main__":
    main()
