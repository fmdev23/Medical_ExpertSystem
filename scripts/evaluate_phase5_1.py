"""Chấm hội thoại và chạy đối chứng Shadow trên fixture tổng hợp đã khóa."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter, process_time

from nlp import fold_text
from scripts.benchmark_nlp_v2 import peak_rss
from shadow_mode import SLOT_FIELDS, ShadowBlocked, provider_configuration, request_proposal, shadow_additions


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/phase5_1_manifest.json"


def load_cases(split):
    manifest = json.loads(MANIFEST.read_text("utf-8"))
    entry = manifest["splits"][split]
    raw = (ROOT / entry["path"]).read_bytes()
    if sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("SHA-256 fixture Phase 5.1 không khớp")
    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if (not cases or len(cases) != len({case["id"] for case in cases}) or any(not case["turns"] for case in cases)):
        raise ValueError("Fixture có phiên trùng hoặc tập rỗng")
    return cases, entry["sha256"]


def unpack(response):
    if response.is_json:
        return response.get_json()
    meta, text, done = [json.loads(line[6:]) for line in response.get_data(as_text=True).splitlines()
                        if line.startswith("data: ")]
    if [item["type"] for item in (meta, text, done)] != ["meta", "text", "done"]:
        raise ValueError("SSE không đủ ba sự kiện")
    return {**meta, "reply": text["content"], "results": done["results"]}


def collect(cases, db, mode):
    os.environ.update(APP_ENV="development", CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                      DIAGNOSIS_MODEL=mode, DIAGNOSIS_CHECKPOINT="", YAI_STORE_PATH=str(db))
    from app import app

    app.config.update(TESTING=True, STORE_PATH=str(db))
    rows = []
    for case in cases:
        client = app.test_client()
        for index, spec in enumerate(case["turns"], 1):
            started = perf_counter()
            response = client.post("/api/chat", json={"message": spec["text"]})
            ms = (perf_counter() - started) * 1000
            rows.append({"id": case["id"], "group": case["group"], "turn": index, "ms": ms,
                         "status": response.status_code, "answer": unpack(response),
                         "saved": client.get("/api/case").get_json()})
    return rows


def question_field(question):
    pending = question or {}
    return pending.get("field") or pending.get("symptom")


def norm(value):
    return fold_text(value).strip() if isinstance(value, str) else value


def subject_of(answer, slot_answer=False):
    subjects = {row.get("experiencer") for row in answer.get("language_entities", [])
                if row.get("entity_type") == "SYMPTOM"}
    if {"self", "other"} <= subjects:
        return "mixed"
    if "other" in subjects:
        return "other"
    if "self" in subjects or slot_answer:
        return "self"
    return "none"


def score(expected, state, *, subject, intent):
    actual = {code: fact["state"] for code, fact in state["facts"].items()}
    wanted = expected["facts"]
    metrics = Counter(symptom_tp=len(wanted.keys() & actual.keys()), symptom_fp=len(actual.keys() - wanted.keys()),
                      symptom_fn=len(wanted.keys() - actual.keys()), state_n=len(wanted),
                      state_ok=sum(actual.get(code) == label for code, label in wanted.items()))
    checks = {"facts": actual == wanted}
    for code, slots in expected.get("slots", {}).items():
        for slot, value in slots.items():
            ok = norm(state["facts"].get(code, {}).get(slot)) == norm(value)
            checks[f"{code}:{slot}"] = ok
            metrics.update(slot_n=1, slot_ok=int(ok))
            if value is None and not ok:
                metrics["unsupported"] += 1
    for key, prediction in (("subject", subject), ("intent", intent)):
        if key in expected:
            checks[key] = prediction == expected[key]
            metrics.update({key + "_ok": int(checks[key]), key + "_n": 1})
    metrics["unsupported"] += metrics["symptom_fp"]
    metrics["unsupported_rows"] = int(metrics["unsupported"] > 0)
    return checks, metrics


def local_turn(expected, row, previous, asked):
    answer, saved = row["answer"], row["saved"]
    pending = question_field(saved.get("followup"))
    answered = expected.get("answered")
    checks, metrics = score(expected, saved, subject=subject_of(answer, bool(answered)),
                            intent=answer.get("primary_intent"))
    checks["http_and_persistence"] = (row["status"] == 200 and answer["facts"] == saved["facts"]
                                      and answer["results"] == saved["results"] and answer["safety"] == saved["safety"]
                                      and answer.get("symptom_details") == saved.get("symptom_details"))
    if answered:
        correct = (question_field(previous.get("followup")) == answered and pending != answered
                   and all(ok for name, ok in checks.items() if ":" in name))
        checks["answered"] = correct
        metrics.update(pending_n=1, pending_ok=int(correct))
    for name, actual in (("pending", pending), ("urgent", saved["urgent"]),
                         ("paused", (saved.get("dialogue") or {}).get("pending_paused", False))):
        if name in expected:
            checks[name] = actual == expected[name]
    if "review" in expected:
        if expected["review"] is None:
            checks["review"] = not answer["safety"]["review"]
        else:
            checks["review"] = expected["review"] in {item["sign"] for item in answer["safety"]["review"]}
    if "other_flag" in expected:
        checks["other_flag"] = expected["other_flag"] in answer["safety"]["other_person_flags"]
    if "reply_any" in expected:
        checks["response"] = any(norm(part) in norm(answer["reply"]) for part in expected["reply_any"])
    if emitted := answer.get("followup"):
        identity = (question_field(emitted), emitted.get("target_symptom"), emitted["text"])
        metrics.update(question_n=1, duplicate_question=int(identity in asked))
        asked.add(identity)
    metrics.update(fallback=int(answer.get("llm_fallback", False)), rows=1, passed=int(all(checks.values())))
    return checks, metrics


def aggregate(values, elapsed):
    total = Counter()
    for value in values:
        total.update(value)

    def rate(numerator, denominator):
        return total[numerator] / total[denominator] if total[denominator] else None

    tp, fp, fn = (total[k] for k in ("symptom_tp", "symptom_fp", "symptom_fn"))
    return {"counts": dict(total), "symptom_precision": tp / (tp + fp) if tp + fp else None,
            "symptom_recall": tp / (tp + fn) if tp + fn else None,
            "symptom_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "state_accuracy": rate("state_ok", "state_n"), "subject_accuracy": rate("subject_ok", "subject_n"),
            "slot_accuracy": rate("slot_ok", "slot_n"), "intent_accuracy": rate("intent_ok", "intent_n"),
            "pending_accuracy": rate("pending_ok", "pending_n"),
            "unsupported_turn_rate": rate("unsupported_rows", "rows"),
            "duplicate_question_rate": rate("duplicate_question", "question_n"),
            "fallback_rate": rate("fallback", "rows"),
            "p50_ms": median(elapsed) if elapsed else None,
            "p95_ms": quantiles(elapsed, n=100, method="inclusive")[94] if len(elapsed) > 1 else (elapsed[0] if elapsed else None)}


def projection(state, proposals):
    """Áp đề xuất lên bản sao để chấm, không phụ thuộc Flask hay SQLite."""
    view = deepcopy(state)
    for row in proposals["facts"]:
        if row["subject"] == "self":
            fact = view["facts"].get(row["code"], {})
            if fact.get("state") != row["state"]:
                fact = {"state": row["state"]}
            view["facts"][row["code"]] = fact
    for row in proposals["slots"]:
        if view["facts"].get(row["code"], {}).get("state") == "present":
            view["facts"][row["code"]][SLOT_FIELDS[row["field"]]] = row["value"]
    return view


def shadow_metrics(statuses, eligible):
    attempts = sum(statuses.values())
    return {"eligible": eligible, "attempted": attempts, "statuses": dict(statuses),
            "json_validity": statuses["ok"] / attempts if attempts else None,
            "timeout_rate": statuses["timeout"] / attempts if attempts else None,
            "fallback_rate": (attempts - statuses["ok"]) / attempts if attempts else None}


def evaluate(cases, rows, *, tokenrouter, shadow_timeout=4):
    raw_rows = iter(rows)
    records, metrics_a, paired = [], {}, {}
    requests, eligible = {}, Counter()
    online = "not_requested"
    if tokenrouter:
        try:
            provider_configuration()
        except ShadowBlocked as error:
            online = str(error)
        else:
            online = "enabled"
    for case in cases:
        previous = {"facts": {}, "followup": None}
        asked = set()
        group = case["group"]
        synthetic = case["source"] == "synthetic"
        if synthetic:
            eligible[group] += len(case["turns"])
        statuses = requests.setdefault(group, Counter())
        for index, expected in enumerate(case["turns"], 1):
            row = next(raw_rows)
            if (row["id"], row["turn"]) != (case["id"], index):
                raise ValueError("Thứ tự capture khác fixture")
            checks, local = local_turn(expected, row, previous, asked)
            record = {"id": case["id"], "turn": index, "checks": checks, "capture": row}
            metrics_a.setdefault(group, []).append((local, row["ms"]))
            if online == "enabled" and synthetic:
                pending = previous.get("followup") or {}
                context = {key: pending[key] for key in ("field", "target_symptom", "symptom") if key in pending}
                context["paused"] = bool((previous.get("dialogue") or {}).get("pending_paused"))
                remote = request_proposal(expected["text"], context, previous["facts"], timeout=shadow_timeout)
                record["shadow"] = remote
                statuses[remote["status"]] += 1
                if proposal := remote["proposal"]:
                    saved = row["saved"]
                    answer = row["answer"]
                    local_intent = answer["primary_intent"]
                    local_subject = subject_of(answer, bool(expected.get("answered")))
                    hybrid = shadow_additions(proposal, expected["text"], previous, saved, local_intent)
                    record["hybrid"] = hybrid
                    variants = (
                        ("A", saved, local_subject, local_intent, row["ms"]),
                        ("B", projection(previous, proposal), proposal["subject"], proposal["intent"], remote["latency_ms"]),
                        ("C", projection(saved, hybrid), local_subject, local_intent, row["ms"] + remote["latency_ms"]),
                    )
                    for variant, state, subject, intent, elapsed in variants:
                        tests, data = score(expected, state, subject=subject, intent=intent)
                        data.update(rows=1, passed=int(all(tests.values())))
                        paired.setdefault(group, {}).setdefault(variant, []).append((data, elapsed))
                if remote["status"] in {"http_401", "http_402", "http_403", "http_404", "http_429"}:
                    online = remote["status"]
            records.append(record)
            previous = row["saved"]
    if next(raw_rows, None) is not None:
        raise ValueError("Capture thừa lượt")
    grouped = {name: aggregate(*zip(*value)) for name, value in metrics_a.items()}
    grouped["all"] = aggregate(*zip(*(item for items in metrics_a.values() for item in items)))
    summary = Counter()
    for counts in requests.values():
        summary.update(counts)
    return {"A": grouped, "paired": {name: {mode: aggregate(*zip(*group)) for mode, group in value.items()}
                                     for name, value in paired.items()},
            "shadow": {"requested": tokenrouter, "status": online, **shadow_metrics(summary, eligible.total()),
                       "groups": {group: shadow_metrics(counts, eligible[group]) for group, counts in requests.items()}},
            "records": records}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("development", "challenge"), default="development")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--from-capture", type=Path)
    cli.add_argument("--model", choices=("auto", "disabled"), default="auto")
    cli.add_argument("--tokenrouter", action="store_true", help="Gọi thử trên fixture tổng hợp khi có opt-in")
    cli.add_argument("--shadow-timeout", type=float, default=4, help="Giới hạn I/O mỗi lần gọi thử, tính bằng giây")
    cli.add_argument("--enforce", action="store_true", help="Báo lỗi nếu một điều kiện A không đạt")
    args = cli.parse_args()
    if not 0 < args.shadow_timeout <= 30:
        cli.error("--shadow-timeout phải lớn hơn 0 và tối đa 30 giây")
    cases, digest = load_cases(args.split)
    args.output.mkdir(parents=True, exist_ok=False)
    cpu = process_time()
    rows = (json.loads(args.from_capture.read_text("utf-8"))["rows"] if args.from_capture else
            collect(cases, (args.output / "qa.sqlite3").resolve(), args.model))
    resources = {"cpu_seconds": round(process_time() - cpu, 3), "peak_working_set_bytes": peak_rss()} if not args.from_capture else None
    result = evaluate(cases, rows, tokenrouter=args.tokenrouter, shadow_timeout=args.shadow_timeout)
    signed = {"suite_sha256": digest, "split": args.split, "resources_A": resources, **result}
    (args.output / "result.json").write_text(json.dumps(signed, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = result["A"]["all"]["counts"]
    print(json.dumps({"A": summary, "shadow": result["shadow"], "resources_A": resources}, ensure_ascii=False))
    return int(args.enforce and summary.get("passed", 0) != summary["rows"])


if __name__ == "__main__":
    raise SystemExit(main())
