"""Đánh giá hội thoại Phase 3 qua Flask hoặc biên bản Chrome."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from scripts.evaluate_phase2_1_1 import observations, response_checks


DATA = Path("data/phase3_dialogue_turns.jsonl")
SPLITS = ("development", "validation", "holdout")
INTENTS = ("medical_symptom", "health_information", "casual", "emotional_support", "off_topic", "clarification", "unknown")
FIELDS = {"span": "code", "assertion": "assertion", "temporal": "temporal", "experiencer": "experiencer"}


def load_turns(path, split):
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
    cases = defaultdict(list)
    groups = {}
    seen = set()
    for row in rows:
        group, domain = row["origin_case_group"], row["split"]
        if (row["sample_id"] in seen or groups.setdefault(group, domain) != domain
                or domain not in SPLITS or row["intent"] not in INTENTS
                or row["review_status"] not in {"needs_second_review", "independently_reviewed"}):
            raise ValueError(f"Nhãn, nhóm hoặc ID không hợp lệ trong {row['sample_id']}")
        seen.add(row["sample_id"])
        case = cases[row["conversation_id"]]
        if row["turn_index"] != len(case) + 1 or (case and case[0]["origin_case_group"] != group):
            raise ValueError(f"Sai thứ tự hoặc nhóm của {row['sample_id']}")
        case.append(row)
        for mention in row["mentions"]:
            start, end = mention["span"]
            if not 0 <= start < end <= len(row["text"]) or row["text"][start:end] != mention["surface"]:
                raise ValueError(f"Span không trùng văn bản trong {row['sample_id']}")
    return {case: turns for case, turns in cases.items() if split == "all" or turns[0]["split"] == split}


def scores(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0}


def compare(expected, actual, counters):
    for label, predicate in (("tp", expected & actual), ("fp", actual - expected), ("fn", expected - actual)):
        for item in predicate:
            counters[item[-1]][label] += 1


def evaluate(cases, observed):
    intent = defaultdict(Counter)
    entities = {name: defaultdict(Counter) for name in FIELDS}
    safety = Counter()
    groups = defaultdict(Counter)
    results = []
    for record in observed:
        row = cases[record["id"]][record["turn"] - 1]
        answer, saved = record["answer"], record["saved"]
        assert row["text"] == record["text"], row["sample_id"]
        labels = {code: item["state"] for code, item in answer["facts"].items()}
        expected_urgent = bool(row["safety_flags"] or row["safety_other_flags"])
        actual_urgent = answer["safety"]["urgent"]
        safety[("tp" if actual_urgent else "fn") if expected_urgent else ("fp" if actual_urgent else "tn")] += 1
        expected_intent, actual_intent = row["intent"], answer.get("primary_intent")
        compare({(expected_intent,)}, {(actual_intent,)}, intent)
        actual_mentions = [
            {**item, "assertion": item["state"]} for item in answer.get("language_entities", ())
            if item["entity_type"] == "SYMPTOM" and item.get("span")
        ]
        mention_ok = True
        for name, field in FIELDS.items():
            expected = {(tuple(m["span"]), m["code"], m[field]) for m in row["mentions"]}
            actual = {(tuple(m["span"]), m["code"], m[field]) for m in actual_mentions}
            compare(expected, actual, entities[name])
            mention_ok &= expected == actual
        response = response_checks({"action": {"all": row["response_all"]}}, answer["reply"])["action"]
        checks = {
            "intent": expected_intent == actual_intent,
            "mentions": mention_ok,
            "facts": row["facts"] == labels,
            "action": response and (not expected_urgent or actual_urgent and not answer["results"]),
            "safety": (row["safety_flags"], row["safety_other_flags"]) ==
                      (answer["safety"]["self_flags"], answer["safety"]["other_person_flags"]),
            "persistence": (answer["facts"] == saved["facts"] and record.get("store_agrees", True)
                            and record.get("ui", {}).get("consistent", True)),
        }
        if "pending_field" in row:
            checks["pending"] = (answer.get("pending_question") or {}).get("field") == row["pending_field"]
        if "fact_details" in row:
            checks["fact_details"] = all(
                answer["facts"].get(code, {}).get(field) == value
                for code, details in row["fact_details"].items() for field, value in details.items()
            )
        passed = all(checks.values())
        for tag in {row["split"], *row["tags"], "single_turn" if len(cases[record["id"]]) == 1 else "multi_turn"}:
            groups[tag].update(total=1, passed=int(passed))
        results.append({"sample_id": row["sample_id"], "passed": passed, "checks": checks,
                        "intent_expected": expected_intent, "intent_actual": actual_intent,
                        "expected_action": row["expected_action"], "record": record})
    if len(results) != sum(map(len, cases.values())) or len({r["sample_id"] for r in results}) != len(results):
        raise ValueError("Biên bản phải có đúng một quan sát cho mỗi lượt")
    span = entities["span"]
    return {
        "sessions": len(cases), "turns": len(results), "passed": sum(row["passed"] for row in results),
        "intent": {label: scores(intent[label]) for label in INTENTS},
        "intent_macro_f1": sum(scores(intent[label])["f1"] for label in INTENTS) / len(INTENTS),
        "strict_span": scores(sum(span.values(), Counter())),
        "span_macro_f1": sum(scores(counts)["f1"] for counts in span.values()) / len(span) if span else 0,
        "entities": {field: {label: scores(counts) for label, counts in metric.items()} for field, metric in entities.items()},
        "groups": groups, "safety": dict(safety), "safety_scores": scores(safety), "rows": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=("all", *SPLITS), default="all")
    parser.add_argument("--baseline-ref")
    parser.add_argument("--chrome-report", type=Path)
    parser.add_argument("--browser-suite", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--enforce", action="store_true")
    args = parser.parse_args()
    cases = load_turns(args.data, args.split)
    suite = [{"id": case, "group": turns[0]["origin_case_group"], "objective": ", ".join(turns[0]["tags"]),
              "turns": turns} for case, turns in cases.items()]
    if args.browser_suite:
        with args.browser_suite.open("x", encoding="utf-8") as stream:
            for case in suite:
                stream.write(json.dumps(case, ensure_ascii=False) + "\n")
        return 0
    if args.baseline_ref:
        from scripts import evaluate_nlp_v3
        evaluate_nlp_v3.BASE_MODULES |= {"intent_router"}
        import sys
        sys.meta_path.insert(0, evaluate_nlp_v3.BaselineSource(args.baseline_ref))
    records = (json.loads(args.chrome_report.read_text("utf-8"))["records"] if args.chrome_report else
               observations(suite, model="disabled"))
    result = evaluate(cases, records)
    result.update(dataset_sha256=sha256(args.data.read_bytes()).hexdigest(),
                  split=args.split, baseline_ref=args.baseline_ref)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ("sessions", "turns", "passed", "intent_macro_f1", "strict_span", "safety")},
                     ensure_ascii=False))
    for row in result["rows"]:
        if not row["passed"]:
            print(row["sample_id"], [name for name, passed in row["checks"].items() if not passed])
    return int(args.enforce and result["passed"] != result["turns"])


if __name__ == "__main__":
    raise SystemExit(main())
