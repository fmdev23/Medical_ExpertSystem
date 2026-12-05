"""Measure the same annotated NLP inputs before and after a change."""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from nlp import extract_symptoms_with_context, split_subject_reports, symptom_language_candidates
from safety import assess_safety


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/nlp_v2_cases.json"
PROFILE = ("confirmed", "denied", "resolved", "unknown")
STATES = ("present", "absent", "resolved", "unknown")


def read_cases():
    data = json.loads(FIXTURE.read_text("utf-8"))
    ids, split_by_group = set(), {}
    for case in data["cases"]:
        if case["id"] in ids or split_by_group.setdefault(case["group"], case["split"]) != case["split"]:
            raise ValueError("Duplicate id or group across splits")
        ids.add(case["id"])
        for span in case.get("spans", {}).values():
            if span not in case["text"]:
                raise ValueError(f"Invalid annotated span in {case['id']}")
    return data


def observe(text):
    own, others = split_subject_reports(text)
    extraction = extract_symptoms_with_context(own)
    other = [extract_symptoms_with_context(part, allow_other_subject=True) for part in others]
    if not own:
        own = ""
    urgent = any(assess_safety(part, {"confirmed_symptoms": found["confirmed"], "intensities": found["intensities"]})["urgent"]
                 for part, found in [(own, extraction), *zip(others, other)])
    return extraction, other, urgent


def facts(extraction):
    return {code: state for field, state in zip(PROFILE, STATES) for code in extraction[field]}


def f_scores(pairs):
    tp, fp, fn = Counter(), Counter(), Counter()
    for true, predicted in pairs:
        tp.update(true & predicted)
        fp.update(predicted - true)
        fn.update(true - predicted)
    hit, wrong, missed = sum(tp.values()), sum(fp.values()), sum(fn.values())
    scores = [2 * tp[k] / (2 * tp[k] + fp[k] + fn[k]) for k in sorted(tp.keys() | fp.keys() | fn.keys())]
    return {"precision": hit / max(1, hit + wrong), "recall": hit / max(1, hit + missed),
            "micro_f1": 2 * hit / max(1, 2 * hit + wrong + missed),
            "macro_f1": sum(scores) / len(scores) if scores else None, "tp": hit, "fp": wrong, "fn": missed}


def peak_rss():
    if platform.system() != "Windows":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong), *((n, ctypes.c_size_t) for n in (
            "peak_working_set", "working_set", "quota_peak_paged", "quota_paged", "quota_peak_nonpaged",
            "quota_nonpaged", "pagefile", "peak_pagefile"))]
    usage = Counters(ctypes.sizeof(Counters))
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    return usage.peak_working_set if fn(k32.GetCurrentProcess(), ctypes.byref(usage), usage.size) else None


def evaluate(cases):
    from importlib import import_module
    try:
        entities = import_module("medical_entities").find_entities
    except ModuleNotFoundError as error:
        if error.name != "medical_entities":
            raise
        entities = None
    measures = {key: [] for key in ("symptom", "assertion", "experiencer", "temporal", "severity", "entity_span")}
    times, failures, candidate_rank = [], [], []
    checks = Counter()
    for case in cases:
        text, expected = case["text"], case["facts"]
        started = perf_counter()
        result, others, urgent = observe(text)
        times.append((perf_counter() - started) * 1000)
        actual = facts(result)
        other = {code: state for part in others for code, state in facts(part).items()}
        measures["symptom"].append((set(expected), set(actual)))
        measures["assertion"].append((set(expected.items()), set(actual.items())))
        annotated_other = case.get("other", {})
        expected_roles = {("self", c) for c in expected} | {("other", c) for c in annotated_other}
        actual_roles = {("self", c) for c in actual} | {("other", c) for c in other}
        measures["experiencer"].append((expected_roles, actual_roles))
        wrong = []
        for label, ok in [("facts", actual == expected), ("other", other == annotated_other)]:
            checks[f"{label}_total"] += 1
            checks[f"{label}_passed"] += ok
            if not ok:
                wrong.append(label)
        if "urgent" in case:
            checks["safety_total"] += 1
            checks["safety_passed"] += urgent == case["urgent"]
            if urgent != case["urgent"]:
                wrong.append("urgent")
        by_code = {m["code"]: m for m in result.get("mentions", [])}
        for field in ("temporal", "severity"):
            if field in case:
                predicted = {code: by_code[code][field] for code in case[field] if field in by_code.get(code, {})}
                measures[field].append((set(case[field].items()), set(predicted.items())))
        if "spans" in case or "entity" in case:
            gold = {(code, "SYMPTOM", text.index(span), text.index(span) + len(span)) for code, span in case.get("spans", {}).items()}
            if "entity" in case:
                code, kind, span = case["entity"]
                gold.add((code, kind, text.index(span), text.index(span) + len(span)))
            targets = {item[:2] for item in gold}
            found = result.get("mentions", []) + (entities(text) if entities else [])
            pred = {(m["code"], m.get("entity_type", "SYMPTOM"), *m["span"]) for m in found
                    if m.get("span") and (m["code"], m.get("entity_type", "SYMPTOM")) in targets}
            measures["entity_span"].append((gold, pred))
        if "candidate" in case:
            options = list(symptom_language_candidates(text, actual))
            candidate_rank.append(options.index(case["candidate"]) + 1 if case["candidate"] in options else None)
        if wrong:
            failures.append({"id": case["id"], "fields": wrong, "facts": actual, "other": other})
    warm = times[1:] or times
    return {"rows": len(cases), "checks": checks, "errors": failures,
            "metrics": {k: {"annotated_rows": len(v), **f_scores(v)} for k, v in measures.items()},
            "candidates": {"queries": len(candidate_rank), "hits_at_1": candidate_rank.count(1),
                           "hits_at_3": sum(rank is not None and rank <= 3 for rank in candidate_rank)},
            "latency_ms": {"first": times[0], "p50": float(np.percentile(warm, 50)), "p95": float(np.percentile(warm, 95))},
            "peak_working_set_bytes": peak_rss()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = read_cases()
    result = {"dataset_version": data["version"], "dataset_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
              "python": platform.python_version(), "scope": data["origin"],
              "results": {split: evaluate([r for r in data["cases"] if r["split"] == split])
                          for split in ("development", "challenge")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({split: {"checks": v["checks"], "latency_ms": v["latency_ms"]}
                      for split, v in result["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
