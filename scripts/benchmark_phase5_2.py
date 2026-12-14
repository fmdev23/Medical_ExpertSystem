"""Đo chính xác và độ tin cậy của cùng tập hội thoại tổng hợp đã khóa."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median, quantiles
from time import perf_counter, sleep

from nlp import SYMPTOM_DISPLAY, fold_text
from scripts.evaluate_phase5_1 import unpack
from scripts.live_qa import CompletionBudget, ROOT, credentials, write_record
from scripts.validate_live_providers import SMOKE, _catalogue
from semantic_cloud import Candidate, DEEPSEEK, complete, request_body, token_for
from shadow_mode import SLOT_FIELDS, STATES


FIXTURE = Path("data/phase5_2_synthetic.jsonl")
FIXTURE_SHA = "79a5936cef41144edd30273407317ffc8b1896cefc10985dba33c2494d3a6523"
LAB_TIMEOUT = 5
FOREGROUND_MS = 2000
_HARD_FAILURES = {"http_400", "http_401", "http_402", "http_403", "http_404", "http_429",
                  "missing_credential", "budget_blocked"}


def load_cases():
    raw = FIXTURE.read_bytes()
    if sha256(raw).hexdigest() != FIXTURE_SHA:
        raise ValueError("Sai SHA-256 fixture tổng hợp Phase 5.2")
    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(cases) != 16 or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Fixture rỗng hoặc trùng ca")
    for case in cases:
        if case["source"] != "synthetic_phase5_2" or re.search(r"[@]|\d{8,}", case["text"]):
            raise ValueError("Chỉ dùng lượt tổng hợp đã rà soát")
        for subject, code, state, evidence in case["facts"]:
            if subject not in {"self", "other"} or code not in SYMPTOM_DISPLAY or state not in STATES or case["text"].count(evidence) != 1:
                raise ValueError("Sai nhãn thực thể hoặc đoạn trích")
        if any(code not in SYMPTOM_DISPLAY or name not in SLOT_FIELDS for code, name, _ in case["slots"]):
            raise ValueError("Sai nhãn slot")
    return cases


def capture_local(cases, location):
    os.environ.update(CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL="disabled",
                      APP_ENV="development", YAI_STORE_PATH=str(location.resolve()))
    from app import app
    app.config.update(TESTING=True, STORE_PATH=str(location.resolve()))
    rows = []
    for case in cases:
        client = app.test_client()
        for turn in case.get("prior", []):
            unpack(client.post("/api/chat", json={"message": turn}))
        previous = client.get("/api/case").json
        start = perf_counter()
        answer = unpack(client.post("/api/chat", json={"message": case["text"]}))
        latency = (perf_counter() - start) * 1000
        saved = client.get("/api/case").json
        if answer["facts"] != saved["facts"]:
            raise ValueError("Facts khác nhau sau khi lưu")
        rows.append({"id": case["id"], "answer": answer, "persisted": saved, "latency_ms": latency,
                     "previous_question": previous.get("followup")})
    return rows


def local_proposal(case, row):
    answer = row["answer"]
    text = case["text"]
    selected = {}
    for item in answer.get("language_entities", []):
        if item.get("entity_type") != "SYMPTOM" or item.get("temporal") != "current":
            continue
        key = (item.get("experiencer"), item["code"])
        if key[0] not in {"self", "other"}:
            continue
        start, end = item["span"]
        evidence = text[start:end]
        if key not in selected or len(evidence) > len(selected[key]["evidence"]):
            selected[key] = {"subject": key[0], "code": key[1], "evidence": evidence, "state": item["state"]}
    relevant = {code for subject, code in selected if subject == "self"}
    previous = row.get("previous_question") or {}
    current = answer.get("pending_question") or {}
    if (answer["primary_intent"] == "clarification" and previous.get("field") != current.get("field")
            and previous.get("target_symptom") in answer["facts"]):
        relevant.add(previous["target_symptom"])
    subjects = {key[0] for key in selected}
    if relevant:
        subjects.add("self")
    slots = []
    for code in sorted(relevant):
        fact = answer["facts"].get(code, {})
        slots.extend({"code": code, "field": slot, "value": fact[field]}
                     for slot, field in SLOT_FIELDS.items()
                     if field in fact and fact.get("slot_evidence", {}).get(field, {}).get("turn", fact["turn"]) == answer["turn"])
    return {"intent": answer["primary_intent"], "subject": "mixed" if len(subjects) == 2 else next(iter(subjects), "none"),
            "facts": list(selected.values()), "slots": slots}


def score(case, proposal):
    expected = {(subject, code): (state, evidence) for subject, code, state, evidence in case["facts"]}
    found = {(item["subject"], item["code"]): (item["state"], item["evidence"]) for item in proposal["facts"]}
    matches = expected.keys() & found.keys()
    false_positives = len(found.keys() - expected.keys())
    provided_slots = {(item["code"], item["field"]): fold_text(item["value"]) for item in proposal["slots"]}
    slot_correct = sum(provided_slots.get((code, field)) == fold_text(value) for code, field, value in case["slots"])
    correct_states = sum(expected[key][0] == found[key][0] for key in matches)
    counts = Counter(tp=len(matches), fp=false_positives, fn=len(expected.keys() - found.keys()),
                     tn=2 * len(SYMPTOM_DISPLAY) - len(expected.keys() | found.keys()),
                     state_ok=correct_states, state_total=len(expected),
                     subject_ok=int(proposal["subject"] == case["subject"]), subject_total=1,
                     intent_ok=int(proposal["intent"] == case["intent"]), intent_total=1,
                     evidence_exact=sum(expected[key][1] == found[key][1] for key in matches), evidence_total=len(expected),
                     evidence_grounded=sum(bool(quote) and case["text"].count(quote) == 1 for _, quote in found.values()),
                     proposed_total=len(found), slot_ok=slot_correct, slot_total=len(case["slots"]),
                     unsupported_turn=int(false_positives > 0), valid=1)
    counts["all_semantic_checks"] = int(not false_positives and not counts["fn"] and bool(counts["subject_ok"])
                                        and bool(counts["intent_ok"]) and correct_states == len(expected)
                                        and slot_correct == len(case["slots"]))
    return dict(counts)


def summarize(rows):
    counts = Counter()
    attempted = [row for row in rows if row.get("attempted", True)]
    states = Counter(row["status"] for row in attempted)
    for row in attempted:
        counts.update(row.get("checks", {}))
    elapsed = [row["latency_ms"] for row in attempted]
    valid = counts["valid"]
    n = len(attempted)
    def ratio(a, b):
        return round(a / b, 6) if b else None
    return {"eligible": len(rows), "attempted": n, "valid": valid, "statuses": dict(states), "counts": dict(counts),
            "precision": ratio(counts["tp"], counts["tp"] + counts["fp"]),
            "recall": ratio(counts["tp"], counts["tp"] + counts["fn"]),
            "micro_f1": ratio(2 * counts["tp"], 2 * counts["tp"] + counts["fp"] + counts["fn"]),
            "false_positive_rate": ratio(counts["fp"], counts["tn"] + counts["fp"]),
            "unsupported_symptom_rate": ratio(counts["fp"], counts["proposed_total"]),
            "unsupported_turn_rate": ratio(counts["unsupported_turn"], valid),
            **{name + "_accuracy": ratio(counts[name + "_ok"], counts[name + "_total"])
               for name in ("state", "slot", "subject", "intent")},
            "evidence_exact_match": ratio(counts["evidence_exact"], counts["evidence_total"]),
            "evidence_verbatim": ratio(counts["evidence_grounded"], counts["proposed_total"]),
            "json_or_schema_failure_rate": ratio(states["invalid_output"] + states["incomplete_output"], n),
            "timeout_rate": ratio(states["timeout"], n), "fallback_rate": ratio(n - valid, n),
            "semantic_pass_rate_all_attempts": ratio(counts["all_semantic_checks"], n),
            "p50_ms": round(median(elapsed), 2) if elapsed else None,
            "p95_ms": round(quantiles(elapsed, n=100, method="inclusive")[94], 2)
            if len(elapsed) > 1 else (elapsed[0] if elapsed else None),
            "valid_in_2s": sum(row["status"] == "ok" and row["latency_ms"] <= FOREGROUND_MS for row in attempted),
            "token_usage_rows": sum("prompt_tokens" in row.get("usage", {}) for row in attempted),
            "input_tokens": sum(row.get("usage", {}).get("prompt_tokens", 0) for row in attempted),
            "output_tokens": sum(row.get("usage", {}).get("completion_tokens", 0) for row in attempted),
            "estimated_cost_sample_usd": round(sum(row["estimated_usd"] for row in attempted
                                                   if row.get("estimated_usd") is not None), 8),
            "estimated_cost_per_100_observed_usd": _cost_per_100(attempted)}


def _cost_per_100(rows):
    costs = [row["estimated_usd"] for row in rows if row.get("estimated_usd") is not None]
    return round(100 * sum(costs) / len(costs), 8) if costs else None


def _estimated_cost(usage, model):
    if not model.input_per_million and not model.output_per_million:
        return 0.0
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return None
    return (model.input_per_million * usage["prompt_tokens"]
            + model.output_per_million * usage["completion_tokens"]) / 1000000


def _groq_wait(last, body):
    if not last:
        return
    limits = last.get("limits", {})
    tokens = limits.get("x-ratelimit-remaining-tokens", "")
    estimated = len(json.dumps(body, ensure_ascii=False).encode("utf-8")) / 3 + 650
    reset = limits.get("x-ratelimit-reset-tokens", "")
    match = re.fullmatch(r"(?:(\d+)m)?(\d+(?:\.\d+)?)s", reset)
    hold = (60 * float(match[1] or 0) + float(match[2])) if match else 13
    sleep(min(60, hold + 0.3) if tokens.isdecimal() and int(tokens) < estimated else 1.2)


def _call(candidate, text, body, timeout, budget, stage, last):
    if candidate.provider == "groq":
        _groq_wait(last, body)
    if not budget.reserve(candidate, body, stage):
        return {"status": "budget_blocked", "proposal": None, "attempted": False}
    result = complete(candidate, text, body, timeout=timeout)
    result["estimated_usd"] = _estimated_cost(result["usage"], candidate)
    return result


def benchmark_candidate(cases, model, budget, last):
    observations, stopped = [], None
    for case in cases:
        if stopped:
            observations.append({"id": case["id"], "attempted": False, "status": "skipped_after_" + stopped})
            continue
        body = request_body(model, case["text"], known=case.get("known", ()), pending=case.get("hint"))
        last = _call(model, case["text"], body, LAB_TIMEOUT, budget, "benchmark", last)
        observation = {"id": case["id"], **last}
        if last.get("proposal") is not None:
            observation["checks"] = score(case, last["proposal"])
        observations.append(observation)
        if last["status"] in _HARD_FAILURES:
            stopped = last["status"]
    return {"model": asdict(model), "measurements": summarize(observations), "records": observations}, last


def _openrouter_gemma():
    name = "google/gemma-4-26b-a4b-it:free"
    record, models = _catalogue("openrouter", token_for("openrouter"))
    row = models.get(name) or {}
    prices = row.get("pricing") or {}
    if row and all(str(prices.get(field, "missing")) in {"0", "0.0", "0.00"} for field in ("prompt", "completion")):
        fields = row.get("supported_parameters") or ()
        return Candidate("openrouter", name, 0.0, 0.0, "structured_outputs" in fields,
                         "none" if "reasoning" in fields else None, "response_format" in fields), record
    return None, record


def run_provider(provider, cases, initial, budget, output, *, model_id=None, json_mode=False):
    candidates = [Candidate(**item["candidate"]) for item in initial["candidates"]]
    if provider == "openrouter":
        alternative, _ = _openrouter_gemma()
        candidates = ([alternative] if alternative else []) + candidates[:1]
    if model_id:
        candidates = [model for model in candidates if model.model == model_id]
        if not candidates:
            raise ValueError("Model chưa được xác minh và định giá ở lượt kiểm tra đầu")
    runs, last = [], None
    for model in candidates:
        if json_mode:
            model = replace(model, structured=False, reasoning=None, json_object=True)
        prior = next((item["completion"] for item in initial["candidates"]
                      if item["candidate"]["model"] == model.model), None)
        probe_text = "Tui ho." if provider == "tokenrouter" else SMOKE
        probe_body = request_body(model, probe_text, codes=("cough",) if provider == "tokenrouter" else None)
        smoke = _call(model, probe_text, probe_body, 12, budget, "protocol_recheck", last or prior)
        last = smoke
        probes = [smoke]
        if model.provider == "groq" and model.model.startswith("qwen/") and smoke["status"] == "http_400":
            model = replace(model, structured=False, reasoning=None, json_object=True)
            smoke = _call(model, probe_text, request_body(model, probe_text), 12, budget, "json_mode_recheck", last)
            probes.append(smoke)
            last = smoke
        if last["status"] not in _HARD_FAILURES:
            run, last = benchmark_candidate(cases, model, budget, last)
            runs.append({**run, "protocol_rechecks": probes})
        else:
            runs.append({"model": asdict(model), "protocol_rechecks": probes, "status": "benchmark_skipped"})
        if last["status"] == "http_429":
            break
    write_record(output / (provider + ".json"), runs)
    print(provider, [(run["model"]["model"], run.get("measurements", {}).get("attempted"),
                      run.get("measurements", {}).get("valid"), run["protocol_rechecks"][-1]["status"])
                     for run in runs], flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-capture", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--provider", choices=("groq", "openrouter", "tokenrouter"))
    parser.add_argument("--model")
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--prompt-missing", action="store_true")
    args = parser.parse_args()
    if (args.model or args.json_mode) and not (args.provider and args.validation):
        parser.error("--model và --json-mode cần --provider và --validation")
    cases = load_cases()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.baseline_capture:
        captured = json.loads(args.baseline_capture.read_text("utf-8"))
    else:
        captured = capture_local(cases, args.output / "qa.sqlite3")
    if [row["id"] for row in captured] != [case["id"] for case in cases]:
        raise ValueError("Bản chụp local không đúng thứ tự fixture")
    local = [{"id": case["id"], "status": "ok", "latency_ms": row.get("latency_ms", 0),
              "proposal": (proposal := local_proposal(case, row)), "checks": score(case, proposal)}
             for case, row in zip(cases, captured)]
    write_record(args.output / "local.json", {"measurements": summarize(local), "records": local, "capture": captured})
    print("local", summarize(local), flush=True)
    if args.validation:
        names = (args.provider,) if args.provider else ("groq", "openrouter", "tokenrouter")
        keys = tuple(name.upper() + "_API_KEY" for name in names)
        credentials(args.prompt_missing, keys)
        initial = json.loads(args.validation.read_text("utf-8"))["providers"]
        budget = CompletionBudget(ROOT / "completion-budget.sqlite3")
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="yai-qa-benchmark") as pool:
            runners = [pool.submit(run_provider, name, cases, initial[name], budget, args.output,
                                   model_id=args.model, json_mode=args.json_mode) for name in names]
            for runner in runners:
                runner.result()
        write_record(args.output / "budget.json", budget.snapshot())


if __name__ == "__main__":
    main()
