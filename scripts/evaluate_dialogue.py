"""Run authored Vietnamese scenarios through the normal Flask chat endpoint."""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("development", "evaluation", "reported_regressions", "generalization", "reported_context")


def generalization_cases(profiles):
    """Exercise each authored symptom profile in multiple independent sessions."""
    for profile in profiles:
        disease = profile["disease"]
        for index, (style, anchor, detail, correction) in enumerate(profile["variants"], 1):
            for order, (first, second) in enumerate(((anchor, detail), (detail, anchor)), 1):
                identifier = f"{disease}-{index}-{order}"
                expected = {"disease": disease, "source": "nhs.uk"}
                yield {"id": identifier + "-single", "style": style,
                       "turns": [{"text": first + ". " + second, **expected}]}
                yield {"id": identifier + "-followup", "style": style, "turns": [
                    {"text": first, "not_disease": disease},
                    {"text": second, **expected},
                    {"text": "Vậy tui bị gì?" if order == 1 else "Giờ tui tính sao?",
                     "intent": "assessment" if order == 1 else "care", "no_question": True, **expected},
                    {"text": correction, "not_disease": disease},
                ]}


def load_scenarios(split="all"):
    if split == "nlp_v3":
        suite = json.loads((ROOT / "data/nlp_v3_devel.json").read_text("utf-8"))
        scenarios = suite["scenarios"].copy()
        for row in suite["cases"]:
            turn = {key: row[key] for key in ("text", "facts", "urgent")}
            if row.get("candidate"):
                turn["question"] = row["candidate"]
            if "reported" in row:
                turn["reported"] = row["reported"]
            scenarios.append({"id": row["id"], "style": "western" if "western" in row["tags"] else "standard",
                              "turns": [turn]})
        return {"scope": suite["source"]}, scenarios
    if split == "nlp_v2":
        path = ROOT / "data/nlp_v2_dialogues.json"
        return {"scope": "NLP v2 engineering dialogues; no clinical labels"}, json.loads(path.read_text("utf-8"))
    suite = json.loads((ROOT / "data/dialogue_cases.json").read_text("utf-8"))
    suite["generalization"].extend(generalization_cases(suite["generalization_matrix"]))
    selected = SPLITS if split == "all" else (split,)
    return suite, [case for name in selected for case in suite[name]]


def compare_turn(turn, reply, saved, questions, totals):
    from nlp import fold_text

    facts = {key: row["state"] for key, row in reply.get("facts", {}).items()}
    profile = saved.get("profile", {})
    results = reply.get("results", [])
    result = [row["disease"] for row in results]
    question = reply.get("followup")
    found = {}
    if "facts" in turn and facts != turn["facts"]:
        found["facts"] = facts
    if "reported" in turn:
        reports = {item["id"]: item["state"] for item in reply.get("reported_conditions", [])}
        if reports != turn["reported"] or saved.get("reported_conditions", []) != reply.get("reported_conditions", []):
            found["reported"] = reports
    if turn.get("condition_question") and (question or {}).get("condition") != turn["condition_question"]:
        found["condition_question"] = question
    for key, value in turn.get("profile", {}).items():
        if fold_text(str(profile.get(key, ""))) != fold_text(value):
            found.setdefault("profile", {})[key] = profile.get(key)
    if reply.get("conversation_intent") != turn.get("intent") and "intent" in turn:
        found["intent"] = reply.get("conversation_intent")
    if bool(reply.get("urgent")) != turn.get("urgent", False):
        found["urgent"] = bool(reply.get("urgent"))
    if (turn.get("disease") and result[:1] != [turn["disease"]]) or (turn.get("no_result") and result):
        found["result"] = result
    if (turn.get("not_disease") in result or
            ("diseases" in turn and set(turn["diseases"]) != set(result))):
        found["result"] = result
    for row in results:
        evidence = row.get("supporting") or []
        if not evidence or any(facts.get(code) != "present" for code in evidence):
            found["unsupported_evidence"] = evidence
        if row.get("confidence") is not None or not row.get("sources"):
            found["unsupported_result"] = row["disease"]
    for key in ("source", "contains"):
        if turn.get(key) and fold_text(turn[key]) not in fold_text(reply.get("reply", "")):
            found[key] = "missing"
    if turn.get("action") and turn["action"] != reply.get("processing", {}).get("diagnosis", {}).get("action"):
        found["action"] = reply.get("processing", {}).get("diagnosis", {}).get("action")
    if turn.get("question") and (question or {}).get("symptom") != turn["question"]:
        found["question"] = question
    if question:
        key = question.get("symptom") or question.get("field") or question["text"]
        totals["questions"] += 1
        if key in questions:
            found["repeat"] = key
            totals["repeated_questions"] += 1
        questions.add(key)
        if len(questions) > 3:
            found["question_budget"] = len(questions)
        if turn.get("no_question") or reply.get("urgent"):
            found["question"] = key
    return found


def evaluate(scenarios, new_case):
    errors, totals, passed = [], Counter(), Counter()
    elapsed = []
    for case in scenarios:
        exchange = new_case(case)
        questions = set()
        for number, turn in enumerate(case["turns"], 1):
            totals["turns"] += 1
            totals[case["style"]] += 1
            status, reply, saved, seconds = exchange(turn, number)
            if seconds is not None:
                elapsed.append(seconds * 1000)
            if status != 200:
                errors.append({"case": case["id"], "turn": number, "http_status": status})
                continue
            found = compare_turn(turn, reply, saved, questions, totals)
            if found:
                errors.append({"case": case["id"], "turn": number, "actual": found})
            else:
                passed["turns"] += 1
                passed[case["style"]] += 1
    report = {"scenarios": len(scenarios), "totals": dict(totals), "passed": dict(passed), "errors": errors}
    if elapsed:
        warm = sorted(elapsed[1:] or elapsed)
        report["timing_ms"] = {"first": round(elapsed[0], 1), "warm_median": round(median(warm), 1),
                               "warm_max": round(warm[-1], 1)}
    return report


def run(scenarios, project, model="auto", *, adult_age=None):
    sys.path.insert(0, str(project))
    os.environ.update(CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL=model)
    from app import app
    from diagnosis import local_model
    from test_app import unpack

    local_model()
    with TemporaryDirectory(prefix="yai-dialogue-") as temp:
        app.config.update(TESTING=True, STORE_PATH=str(Path(temp) / "evaluation.sqlite3"))

        def new_case(case):
            client = app.test_client()
            if adult_age is not None:
                client.post("/api/chat", json={"message": f"Tôi {adult_age} tuổi."})
                if client.get("/api/case").json["profile"].get("age") != adult_age:
                    raise ValueError("Adult context was not recorded")

            def exchange(turn, number):
                started = perf_counter()
                response = client.post("/api/chat", json={"message": turn["text"]})
                seconds = perf_counter() - started
                if response.status_code != 200:
                    return response.status_code, {}, {}, seconds
                return 200, unpack(response), client.get("/api/case").json, seconds

            return exchange

        return evaluate(scenarios, new_case)


def run_chrome(scenarios, path):
    report = json.loads(path.read_text("utf-8"))
    rows = report["dialogue_records"]
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id) or not {case["id"] for case in scenarios}.issubset(by_id):
        raise ValueError("Chrome report must contain each selected dialogue scenario exactly once")

    def new_case(case):
        observed = by_id[case["id"]]
        turns = observed.get("turns", [])
        if len(turns) != len(case["turns"]) and not observed.get("error"):
            raise ValueError(f"Chrome report has a different turn count for {case['id']}")

        def exchange(turn, number):
            if observed.get("error"):
                return 0, {}, {}, None
            row = turns[number - 1]
            return 200, dict(row["meta"], reply=row["reply"], results=row["results"]), row, None

        return exchange

    checked = evaluate(scenarios, new_case)
    checked["browser"] = report["browser"]["product"]
    if report.get("engineering_age_preamble") is not None:
        checked["engineering_age_preamble"] = report["engineering_age_preamble"]
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*SPLITS, "all", "nlp_v2", "nlp_v3"), required=True)
    parser.add_argument("--model", choices=("auto", "disabled"), default="auto")
    parser.add_argument("--adult-age", type=int, help="Separate engineering replay with an explicit age before each scenario")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chrome-report", type=Path, help="Score the observations recorded by check_chrome.mjs --all")
    args = parser.parse_args()
    if args.adult_age is not None and (not 18 <= args.adult_age <= 120 or args.chrome_report):
        parser.error("--adult-age requires a Flask replay and an age between 18 and 120")
    suite, scenarios = load_scenarios(args.split)
    observations = (run_chrome(scenarios, args.chrome_report) if args.chrome_report
                    else run(scenarios, args.project.resolve(), args.model, adult_age=args.adult_age))
    report = {"split": args.split, "scope": suite["scope"], "model": "auto" if args.chrome_report else args.model,
              **observations}
    if args.adult_age is not None:
        report["engineering_age_preamble"] = args.adult_age
    if args.split in {"generalization", "all"}:
        report["exercised_topics"] = sorted({profile["topic"] for profile in suite["generalization_matrix"]})
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", "utf-8")
    print(text)
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
