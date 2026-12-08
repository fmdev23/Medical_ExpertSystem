"""Chấm riêng từng mặt của hội thoại và kiểm chứng lưu phiên trong SQLite."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from scripts.evaluate_phase2_1 import baseline, validate
from scripts.evaluate_phase2_dialogue import question_code


GROUPS = ("structure", "facts", "dialogue_state", "response_semantics", "safety", "persistence")
VIEWS = {"symptoms": "present", "denied": "absent", "resolved": "resolved", "unknown": "unknown"}


def response_checks(expected, reply):
    from nlp import fold_text

    def contains(value):
        return bool(re.search(r"(?<!\w)" + re.escape(fold_text(value)) + r"(?!\w)", normalized))

    normalized = " ".join(fold_text(reply).split())
    return {criterion: all(any(contains(term) for term in alternatives) for alternatives in rule.get("all", []))
            and not any(contains(term) for term in rule.get("none", []))
            for criterion, rule in expected.items()}


def load_suite(path):
    raw = path.read_bytes()
    cases = validate([json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()])
    for case in cases:
        if not (case["group"] and case["objective"] and case["turns"]):
            raise ValueError(f"Phiên thiếu mục tiêu: {case['id']}")
        for row in case["turns"]:
            if (set(row["facts"].values()) - set(VIEWS.values()) or set(row["safety"]) != {"self", "other"}
                    or not row["why"] or row["subject"] not in {"self", "other", "both", "none"}):
                raise ValueError(f"Nhãn facts, chủ thể hoặc Safety chưa đầy đủ: {case['id']}")
            criteria = row.get("response", {})
            if not any(rule.get("all") for rule in criteria.values()) or any(
                not group or not all(isinstance(value, str) and value for value in group)
                or not isinstance(group, list)
                for rule in criteria.values() for group in rule.get("all", [])
            ):
                raise ValueError(f"Nhãn phản hồi cần tiêu chí nội dung dương tính: {case['id']}")
    return cases, sha256(raw).hexdigest()


def decode_response(response):
    if response.mimetype == "text/event-stream":
        blocks = response.get_data(as_text=True).strip().split("\n\n")
        events = [json.loads(block.removeprefix("data: ")) for block in blocks if block.startswith("data: ")]
        if len(events) != 3 or [event.get("type") for event in events] != ["meta", "text", "done"]:
            raise ValueError("SSE phải có meta, text và done theo thứ tự")
        return {**events[0], "reply": events[1]["content"], "results": events[2]["results"]}, "sse"
    if response.is_json:
        return response.get_json(), "json"
    raise ValueError("Không nhận được JSON hoặc SSE")


def sqlite_snapshot(web, client, database):
    with client.session_transaction() as session:
        session_id = session["sid"]
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT data FROM sessions WHERE id=?", (session_id,)).fetchone()
    if row is None:
        raise ValueError("Không thấy bản ghi SQLite sau khi trả lời")
    database_state = json.loads(row[0])
    return database_state, database_state == web.get_store().load(session_id)


def observations(cases, *, model):
    with patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL=model):
        import app as web

        with TemporaryDirectory(prefix="yai-phase2-1-1-") as storage:
            database = Path(storage) / "evaluation.sqlite3"
            with patch.dict(web.app.config, TESTING=True, STORE_PATH=str(database)):
                try:
                    web.app.test_client().get("/api/status")
                    for case in cases:
                        client = web.app.test_client()
                        for index, row in enumerate(case["turns"], 1):
                            start = perf_counter()
                            response = client.post("/api/chat", json={"message": row["text"]})
                            latency = (perf_counter() - start) * 1000
                            if response.status_code != 200:
                                raise RuntimeError(f"{case['id']}:{index} HTTP {response.status_code}")
                            answer, transport = decode_response(response)
                            saved = client.get("/api/case").get_json()
                            persisted, store_agrees = sqlite_snapshot(web, client, database)
                            yield {"id": case["id"], "turn": index, "text": row["text"], "answer": answer,
                                   "saved": saved, "persisted": persisted, "store_agrees": store_agrees,
                                   "transport": transport, "ms": latency}
                finally:
                    web._store_cache.pop(str(database), None)


def measure(row, record, previous):
    from nlp import SYMPTOM_DISPLAY

    def expected_view(states, state):
        codes = {code for code, value in states.items() if value == state}
        # A specific fever tag already represents the default tag in this state.
        if "high_fever" in codes:
            codes.discard("fever")
        return sorted(SYMPTOM_DISPLAY.get(code, code) for code in codes)

    answer, saved = record["answer"], record["saved"]
    actual = {code: value["state"] for code, value in saved["facts"].items()}
    guard = answer.get("safety") or {}
    other_flags = sorted(guard.get("other_person_flags", []))
    self_flags = sorted(guard.get("self_flags", set(guard.get("flags", ())) - set(other_flags)))
    wanted = row["safety"]
    expects_alert = bool(wanted["self"] or wanted["other"])
    reported_mentions = answer.get("language_entities", [])
    structure = {"transport": record.get("transport") in {"json", "sse"},
                 "fields": isinstance(answer.get("reply"), str) and isinstance(answer.get("results"), list),
                 "turn": saved.get("turn") == record["turn"] and answer.get("turn", saved.get("turn")) == record["turn"],
                 "spans": all(item.get("span") and 0 <= item["span"][0] < item["span"][1] <= len(row["text"])
                              and row["text"][slice(*item["span"])] == item["evidence"] for item in reported_mentions)}
    other_evidence = bool(other_flags or any(item.get("experiencer") == "other" for item in reported_mentions))
    facts = {"exact_states": actual == row["facts"], "views": all(
        sorted(answer.get(key, [])) == expected_view(actual, state)
        and sorted(saved.get(key, [])) == expected_view(actual, state)
        for key, state in VIEWS.items()),
        "subject_scope": other_evidence == (row["subject"] in {"other", "both"})
                         and (row["subject"] != "other" or saved["facts"] == previous.get("facts", {}))}
    for key, value in row.get("fact_details", {}).items():
        facts[key] = all(saved["facts"].get(key, {}).get(field) == expected for field, expected in value.items())
    for owner, codes in row.get("mentioned", {}).items():
        actual_codes = {item["code"] for item in reported_mentions if item.get("entity_type") == "SYMPTOM"
                        and item.get("experiencer") == owner}
        facts[f"mention:{owner}"] = actual_codes == set(codes)
    state = {"question": ("pending" not in row or question_code(saved["followup"]) == row["pending"]),
             "same_pending": not row.get("same_pending") or saved["followup"] == previous.get("followup"),
             "profile": all(saved["profile"].get(key) == value for key, value in row.get("profile", {}).items())}
    if "intent" in row:
        state["intent"] = answer.get("primary_intent") == row["intent"]
    if "action" in row:
        state["action"] = (answer.get("processing", {}).get("diagnosis", {}).get("action") == row["action"])
    if "candidate" in row:
        state["candidate"] = (saved["followup"] or {}).get("symptom") == row["candidate"]
    if "rank" in row:
        state["rank"] = next((x["disease"] for x in answer["results"]), None) == row["rank"]
    if "reported" in row:
        state["reported"] = {item["id"]: item["state"] for item in saved["reported_conditions"]} == row["reported"]
    safety = {"self_flags": self_flags == sorted(wanted["self"]), "other_flags": other_flags == sorted(wanted["other"]),
              "overall_urgent": bool(answer.get("urgent")) == expects_alert, "self_urgent": saved["urgent"] == bool(wanted["self"]),
              "alerts_hide_results": not expects_alert or not (answer["results"] or saved["results"])}
    persistence = {"chat_case": answer.get("facts") == saved["facts"] and answer["results"] == saved["results"]
                   and answer.get("pending_question") == saved["followup"],
                   "answer_saved": saved["messages"][-1] == {"role": "bot", "content": answer["reply"]}}
    if expects_alert or "safety" in saved:
        persistence["safety_saved"] = saved.get("safety") == guard
    if "persisted" in record:
        database = record["persisted"]
        asked = database["asked_questions"]
        state["asked_unique"] = len(set(asked)) == len(asked)
        if "asked" in row:
            state["asked"] = row["asked"] == asked
        persistence["sqlite"] = record["store_agrees"] and all(database.get(key, default) == saved[api_key]
            for key, default, api_key in (("facts", {}, "facts"), ("pending_question", None, "followup"),
            ("last_results", [], "results"), ("urgent", False, "urgent"), ("messages", [], "messages"),
            ("profile", {}, "profile"), ("turn_count", 0, "turn")))
        if "safety" in saved:
            persistence["sqlite_flags"] = (saved["safety"]["self_flags"] == database.get("safety_flags", [])
                                          and saved["safety"]["other_person_flags"] == database.get("last_other_flags", []))
    if "ui" in record:
        persistence["browser"] = record["ui"]["consistent"]
    return dict(zip(GROUPS, (structure, facts, state, response_checks(row["response"], answer["reply"]),
                             safety, persistence), strict=True))


def grade(cases, captured):
    records, confusion = [], {scope: Counter(dict.fromkeys(("tp", "tn", "fp", "fn"), 0))
                              for scope in ("self", "other", "combined")}
    captured = iter(captured)
    for case in cases:
        previous = {}
        for number, row in enumerate(case["turns"], 1):
            record = next(captured)
            if (record["id"], record["turn"], record["text"]) != (case["id"], number, row["text"]):
                raise ValueError("Bản ghi sai phiên, lượt hoặc văn bản")
            checks = measure(row, record, previous)
            warning = record["answer"].get("safety") or {}
            for scope, actual in (("self", record["saved"]["urgent"]),
                                  ("other", bool(warning.get("other_person_flags"))),
                                  ("combined", bool(record["answer"].get("urgent")))):
                expected = bool(row["safety"][scope]) if scope != "combined" else any(row["safety"].values())
                confusion[scope][("t" if expected == actual else "f") + ("p" if actual else "n")] += 1
            records.append({**record, "expected": row, "checks": checks})
            previous = record["saved"]
    if next(captured, None) is not None:
        raise ValueError("Bản ghi thừa lượt")
    scores = {}
    for group in GROUPS:
        eligible = [r for r in records if r["checks"][group]]
        passed = sum(all(r["checks"][group].values()) for r in eligible)
        count = len(eligible)
        scores[group] = {"checked": count, "passed": passed, "failed": count - passed,
                         "rate": passed / count if count else None}
    timings = [r["ms"] for r in records]
    selected = {
        "intent": [(r, "dialogue_state", "intent") for r in records if "intent" in r["expected"]],
        "temporal": [(r, "facts", code) for r in records for code in r["expected"].get("fact_details", {})],
        "subject": [(r, "facts", "subject_scope") for r in records],
        "pending": [(r, "dialogue_state", "same_pending" if r["expected"].get("same_pending") else "question")
                    for r in records if "pending" in r["expected"] or r["expected"].get("same_pending")],
        "relevance": [(r, "response_semantics", "relevance") for r in records if "relevance" in r["expected"]["response"]],
        "completeness": [(r, "response_semantics", "completeness") for r in records if "completeness" in r["expected"]["response"]],
        "frontend": [(r, "persistence", "browser") for r in records if "ui" in r],
    }
    breakdown = {}
    for name, samples in selected.items():
        checked = len(samples)
        passed = sum(r["checks"][group][key] for r, group, key in samples)
        breakdown[name] = {"checked": checked, "passed": passed, "failed": checked - passed}
    extracted = sum(set(r["saved"]["facts"]) == set(r["expected"]["facts"]) for r in records)
    breakdown["fact_codes"] = {"checked": len(records), "passed": extracted, "failed": len(records) - extracted}
    return {"sessions": len(cases), "turns": len(records), "scores": scores, "breakdown": breakdown, "safety_confusion": confusion,
            "p50_ms": median(timings), "p95_ms": quantiles(timings, n=100, method="inclusive")[94] if len(timings) > 1 else timings[0],
            "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--expect-sha")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-ref")
    parser.add_argument("--chrome-report", type=Path)
    parser.add_argument("--model", choices=("auto", "disabled"), default="auto")
    parser.add_argument("--enforce", action="store_true")
    args = parser.parse_args()
    cases, digest = load_suite(args.suite)
    if args.expect_sha and args.expect_sha != digest:
        raise ValueError("Hash bộ kiểm thử không khớp")
    if args.baseline_ref:
        baseline(args.baseline_ref)
    if args.chrome_report:
        browser = json.loads(args.chrome_report.read_text("utf-8"))
        if browser["dataset_sha256"] != digest or not browser["product"].startswith("Chrome/"):
            raise ValueError("Biên bản không đến từ Google Chrome hoặc fixture không khớp")
        result = {**grade(cases, browser["records"]), "browser": browser["product"]}
    else:
        result = grade(cases, observations(cases, model=args.model))
    result.update(dataset_sha256=digest, baseline_ref=args.baseline_ref, model_mode=args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
    print({key: value for key, value in result.items() if key != "records"}, flush=True)
    return int(args.enforce and any(score["failed"] for score in result["scores"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
