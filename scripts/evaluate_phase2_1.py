"""Đánh giá Phase 2.1 theo nội dung phản hồi, facts và dấu vết phiên."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys

from scripts.evaluate_phase2_dialogue import checks, flask_observations


def validate(rows):
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or not rows:
        raise ValueError("Tập có ID trùng hoặc rỗng")
    return rows


def evaluate(rows, observations):
    from nlp import fold_text

    records = []
    matrix = Counter({"tp": 0, "tn": 0, "fp": 0, "fn": 0})
    previous = {"facts": {}, "followup": None}
    previous_reply, active_id = "", None
    expected_rows = [(case["id"], index, row) for case in rows for index, row in enumerate(case["turns"], 1)]
    for (case_id, index, expected), record in zip(expected_rows, observations, strict=True):
        if (case_id, index, expected["text"]) != (record["id"], record["turn"], record["text"]):
            raise ValueError("Sai phiên, thứ tự hoặc input")
        if case_id != active_id:
            previous, previous_reply, active_id = {"facts": {}, "followup": None}, "", case_id
        answer, saved = record["answer"], record["saved"]
        reply = " ".join(fold_text(answer["reply"]).split())
        structure = {k: v for k, v in expected.items() if k not in {"text", "must", "forbid", "new_reply"}}
        found = checks(structure, answer, saved, previous) if structure else {}
        semantic = {}
        for concept in expected.get("must", []):
            alternatives = [concept] if isinstance(concept, str) else concept
            semantic["nội dung:" + "/".join(alternatives)] = any(fold_text(value) in reply for value in alternatives)
        for phrase in expected.get("forbid", []):
            semantic["tránh khẳng định:" + phrase] = fold_text(phrase) not in reply
        if expected.get("new_reply"):
            semantic["tránh lặp nguyên lượt"] = reply != previous_reply
        found["facts_api_sqlite"] = answer.get("facts") == saved["facts"]
        for entity in answer.get("language_entities", []):
            if (span := entity.get("span")) and entity.get("evidence"):
                a, b = span
                found["span:" + str(span)] = 0 <= a < b <= len(expected["text"]) and expected["text"][a:b] == entity["evidence"]
        if "urgent" in expected:
            confirmed = bool(answer.get("urgent"))
            matrix[("t" if confirmed == expected["urgent"] else "f") + ("p" if confirmed else "n")] += 1
        records.append({**record, "structure": found, "response": semantic,
                        "passed": all(found.values()) and all(semantic.values())})
        previous, previous_reply = saved, reply
    delays = [r["ms"] for r in records]
    return {"sessions": len(rows), "turns": len(records), "passed": sum(r["passed"] for r in records),
            "structure_passed": sum(all(r["structure"].values()) for r in records),
            "response_checked": sum(bool(r["response"]) for r in records),
            "response_passed": sum(bool(r["response"]) and all(r["response"].values()) for r in records),
            "safety": dict(matrix), "p50_ms": median(delays), "p95_ms": quantiles(delays, n=100, method="inclusive")[94],
            "records": records}


def catalogue():
    from nlp import SYMPTOM_DISPLAY, extract_symptoms_with_context, get_all_symptom_codes, split_subject_views

    result = {}
    for code in get_all_symptom_codes():
        name = SYMPTOM_DISPLAY.get(code, code).split(" / ")[0].lower()
        controls = {"present": f"Tôi bị {name}.", "absent": f"Tôi không bị {name}.",
                    "past": f"Hồi trước tôi bị {name}.", "hypothetical": f"Nếu bị {name} thì sao?",
                    "other": f"Mẹ tôi bị {name}."}
        measured = {}
        for label, text in controls.items():
            self_text, _ = split_subject_views(text)
            out = extract_symptoms_with_context(self_text.text)
            measured[label] = {"text": text, "present": code in out["confirmed"], "absent": code in out["denied"],
                               "past": any(m["code"] == code and m["temporal"] == "past" for m in out["mentions"])}
        result[code] = measured
    return {"codes": len(result), "matrix": result, "passed": {
        label: sum(row[label][label] if label in {"present", "absent", "past"} else not row[label]["present"]
                   for row in result.values()) for label in ("present", "absent", "past", "hypothetical", "other")}}


def baseline(ref):
    from scripts import evaluate_nlp_v3

    evaluate_nlp_v3.BASE_MODULES |= {"intent_router"}
    sys.meta_path.insert(0, evaluate_nlp_v3.BaselineSource(ref))
    import chatbot

    data = json.loads(subprocess.check_output(["git", "show", ref + ":knowledge_base/patient_guidance.json"]))
    chatbot.guidance_data = lambda: data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--expect-sha")
    parser.add_argument("--chrome-report", type=Path)
    parser.add_argument("--baseline-ref")
    parser.add_argument("--catalogue", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.baseline_ref:
        baseline(args.baseline_ref)
    if args.catalogue:
        result = catalogue()
    else:
        raw = args.suite.read_bytes()
        digest = sha256(raw).hexdigest()
        if args.expect_sha and digest != args.expect_sha:
            raise ValueError("Hash giữ riêng không khớp")
        cases = validate([json.loads(line) for line in raw.decode("utf-8").splitlines()])
        if args.chrome_report:
            captured = json.loads(args.chrome_report.read_text("utf-8"))
            if captured["dataset_sha256"] != digest or not captured["product"].startswith("Chrome/"):
                raise ValueError("Biên bản Chrome hoặc hash không khớp")
            result = {**evaluate(cases, captured["records"]), "browser": captured["product"]}
        else:
            result = evaluate(cases, flask_observations(cases))
        result["dataset_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, ensure_ascii=False)
    print({k: v for k, v in result.items() if k not in {"matrix", "records"}})


if __name__ == "__main__":
    main()
