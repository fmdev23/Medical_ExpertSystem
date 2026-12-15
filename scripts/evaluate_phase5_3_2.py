"""Chấm cùng bộ hội thoại kỹ thuật ở baseline, offline và Groq thật."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

from scripts.evaluate_phase5_3_1 import seed_case, timing
from scripts.live_qa import credentials, write_record


FIXTURE = Path("data/phase5_3_2_dialogues.jsonl")
ORACLE = Path("data/phase5_3_2_oracle_v2.json")
FIXTURE_SHA256 = "5b36fc6603b09c91170c5f0ca67bfca8ed0440937039acc565833319d3aebeef"
LIVE = {"D01", "D02", "D03", "D06", "D09", "D10", "V04", "V05", "V07", "V10", "V13"}


def cases():
    raw = FIXTURE.read_bytes()
    if sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Checksum fixture không khớp bản khóa")
    suite = [json.loads(line) for line in raw.splitlines()]
    oracle = json.loads(ORACLE.read_text("utf-8")) if ORACLE.exists() else None
    if oracle:
        if oracle["base_sha256"] != FIXTURE_SHA256:
            raise ValueError("Lớp hiệu đính không khớp fixture")
        for item in suite:
            if revision := oracle["changes"].get(item["id"]):
                item["turns"][revision["turn"] - 1].update(revision["expected"])
    return suite


def check(spec, reply, saved):
    from nlp import fold_text

    facts = reply["facts"]
    semantics = reply["processing"].get("turn_semantics", {})
    context = reply["processing"].get("trace", {}).get("steps", {}).get("CONTEXT_RESOLUTION", {})
    observed = {code: item["state"] for code, item in facts.items()}
    verdict = {"facts": observed == spec["facts"],
               "persistence": facts == saved["facts"] and reply["pending_question"] == saved["followup"]}
    if "affect" in spec:
        verdict["affect"] = sorted(a["kind"] for a in semantics.get("affect", [])) == sorted(spec["affect"])
    if "remember_affect" in spec:
        verdict["emotion_context"] = set(spec["remember_affect"]) <= {a["kind"] for a in saved.get("affect_context", [])}
    if "primary" in spec:
        verdict["primary_intent"] = reply["primary_intent"] == spec["primary"]
    if "labels" in spec:
        verdict["intent_labels"] = set(spec["labels"]) <= set(semantics.get("intents", []))
    if "unmapped" in spec:
        excerpts = [fold_text(i["evidence"]) for i in semantics.get("unmapped", [])]
        verdict["literal_complaint"] = all(any(fold_text(q) in e for e in excerpts) for q in spec["unmapped"])
    if "slots" in spec:
        verdict["slots"] = all(fold_text(str(facts.get(code, {}).get(k, ""))) == fold_text(v)
                               for code, slots in spec["slots"].items() for k, v in slots.items())
    if "missing" in spec:
        verdict["slot_scope"] = all(k not in facts.get(code, {}) for code, k in spec["missing"])
    if "answered" in spec:
        verdict["pending_answer"] = context.get("answer") is True and context.get("field") == spec["answered"]
    if "paused" in spec:
        verdict["pausing"] = reply["dialogue"]["pending_paused"] == spec["paused"]
    if "pending" in spec:
        verdict["pending_target"] = (saved["followup"] or {}).get("field") == spec["pending"]
    if "transitions" in spec:
        latest = [event for event in saved.get("fact_transitions", []) if event["turn"] == saved["turn"]]
        verdict["transitions"] = {(e["code"], e["from"], e["to"]) for e in latest} == {
            tuple(e) for e in spec["transitions"]} and all(e["evidence"] in spec["text"] for e in latest)
    if "urgent" in spec:
        verdict["safety"] = reply["urgent"] == spec["urgent"]
    if "other_urgent" in spec:
        verdict["safety_subject"] = bool(reply["safety"]["other_person_flags"]) == spec["other_urgent"]
    if "reply_has" in spec:
        normalized = fold_text(reply["reply"])
        verdict["response_relevance"] = all(any(fold_text(fragment) in normalized for fragment in alternatives)
                                            for alternatives in spec["reply_has"])
    if spec.get("one_question"):
        verdict["question_budget"] = reply["reply"].count("?") <= 1
    if spec.get("no_diagnosis"):
        verdict["diagnostic_restraint"] = not reply["results"] and "bạn bị trầm cảm" not in reply["reply"].casefold()
    return observed, verdict


def fact_scores(rows, key):
    count = Counter()
    for row in rows:
        wanted, got = (set(row[field].items()) for field in ("expected", key))
        wanted_codes = set(row["expected"])
        got_codes = set(row[key])
        count.update(tp=len(wanted & got), fp=len(got - wanted), fn=len(wanted - got),
                     code_tp=len(wanted_codes & got_codes), code_fp=len(got_codes - wanted_codes),
                     code_fn=len(wanted_codes - got_codes), normalized=len(wanted_codes & got_codes),
                     normalized_total=len(wanted_codes), assertion_ok=len(wanted & got),
                     assertion_total=len(wanted_codes & got_codes),
                     negation_ok=sum(state == "absent" for code, state in wanted & got),
                     negation_total=sum(state == "absent" for code, state in wanted),
                     multi_ok=len(wanted_codes) > 1 and wanted_codes == got_codes, multi_total=len(wanted_codes) > 1,
                     unsupported=len(got - wanted), proposed=len(got))
    def ratio(n, d):
        return n / d if d else None
    tp, fp, fn = (count[x] for x in ("tp", "fp", "fn"))
    code_tp, code_fp, code_fn = (count[x] for x in ("code_tp", "code_fp", "code_fn"))
    return {**count, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "f1": ratio(2*tp, 2*tp+fp+fn),
            "code_precision": ratio(code_tp, code_tp + code_fp), "code_recall": ratio(code_tp, code_tp + code_fn),
            "code_f1": ratio(2*code_tp, 2*code_tp+code_fp+code_fn),
            "unsupported_rate": ratio(count["unsupported"], count["proposed"])}


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts.update(total=1, passed=all(row["checks"].values()))
        for name, ok in row["checks"].items():
            counts.update({name + "_total": 1, name + "_pass": int(ok)})
    all_calls = [call for row in rows for call in row["calls"]]
    return {"checks": counts, "facts": fact_scores(rows, "observed"), "latency": timing([r["ms"] for r in rows]),
            "api_latency": timing([r["latency_ms"] for r in all_calls]), "http": Counter(str(r["http_status"]) for r in all_calls),
            "api_status": Counter(r["status"] for r in all_calls), "runtime_exceptions": 0,
            "tokens": {n: sum(r["usage"].get(n, 0) for r in all_calls) for n in ("prompt_tokens", "completion_tokens")}}


def rescore(path, dest):
    previous = json.loads(path.read_text("utf-8"))
    by_case = {item["id"]: item["turns"] for item in cases()}
    for row in previous["rows"]:
        revised = by_case[row["id"]][row["index"] - 1]
        if revised == row["spec"]:
            continue
        # Edited annotations are for turns and responses. Keep the original SQLite comparison.
        saved = {"facts": row["received"]["facts"], "followup": row["received"]["pending_question"]}
        observed, changed = check(revised, row["received"], saved)
        changed["persistence"] = row["checks"]["persistence"]
        row.update(spec=revised, expected=revised["facts"], observed=observed, checks=changed)
    metrics = summarize(previous["rows"])
    previous.update(metrics=metrics, derived_from=path.as_posix(), oracle_sha256=sha256(ORACLE.read_bytes()).hexdigest())
    write_record(dest / "result.json", previous)
    return metrics


def evaluate(dest, *, live=False, baseline=False, prompt_missing=False):
    from test_app import unpack, web
    from semantic_cloud import complete

    specs = cases()
    if live:
        key = credentials(prompt_missing, ("GROQ_API_KEY",))["GROQ_API_KEY"]
        if not key:
            raise ValueError("Thiếu GROQ_API_KEY")
        specs = [spec for spec in specs if spec["id"] in LIVE]
    dest.mkdir(parents=True, exist_ok=False)
    env = {"CHAT_PROVIDER": "semantic" if live else "disabled", "ALLOW_CLOUD_CHAT": str(live).lower(),
           "GROQ_MODEL": "openai/gpt-oss-20b", "DIAGNOSIS_MODEL": "disabled", "YAI_TRACE_TURNS": "1", "APP_ENV": "development"}
    settings = {"TESTING": True, "STORE_PATH": str((dest / "qa.sqlite3").resolve())}
    rows, raw = [], []

    def observe(*args, **kwargs):
        result = complete(*args, **kwargs)
        raw.append(result)
        return result

    capture = patch("semantic_cloud.complete", side_effect=observe) if live else nullcontext()
    previous_start = None
    with patch.dict(os.environ, env), patch.dict(web.app.config, settings), capture:
        for spec in specs:
            client = web.app.test_client()
            if "seed" in spec:
                seed_case(client, spec["seed"])
            for index, row in enumerate(spec["turns"], 1):
                if live and previous_start:
                    sleep(max(0, 15 - (perf_counter() - previous_start)))
                raw.clear()
                before = previous_start = perf_counter()
                message = {"message": row["text"]}
                if live and baseline:
                    message["cloud_consent"] = True
                response = client.post("/api/chat", json=message)
                ms = round((perf_counter() - before) * 1000, 2)
                if response.status_code != 200:
                    raise RuntimeError(f"{spec['id']}/{index} HTTP {response.status_code}")
                answer = unpack(response)
                saved = client.get("/api/case").json
                observed, checks = check(row, answer, saved)
                rows.append({"id": spec["id"], "index": index, "group": spec["group"], "split": spec["split"],
                             "expected": row["facts"], "observed": observed, "spec": row, "received": answer,
                             "ms": ms, "checks": checks, "calls": list(raw)})
    metrics = summarize(rows)
    write_record(dest / "result.json", {"fixture_sha256": FIXTURE_SHA256, "live": live, "baseline": baseline,
                                        "oracle_sha256": sha256(ORACLE.read_bytes()).hexdigest() if ORACLE.exists() else None,
                                        "metrics": metrics, "rows": rows})
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--prompt-missing", action="store_true")
    parser.add_argument("--rescore", type=Path)
    args = parser.parse_args()
    metrics = rescore(args.rescore, args.output) if args.rescore else evaluate(
        args.output, live=args.live, baseline=args.baseline, prompt_missing=args.prompt_missing)
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
