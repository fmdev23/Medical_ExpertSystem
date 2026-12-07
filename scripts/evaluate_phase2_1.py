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
        novelty = reply != previous_reply if expected.get("new_reply") else None
        found["facts_api_sqlite"] = answer.get("facts") == saved["facts"]
        for entity in answer.get("language_entities", []):
            if (span := entity.get("span")) and entity.get("evidence"):
                a, b = span
                found["span:" + str(span)] = 0 <= a < b <= len(expected["text"]) and expected["text"][a:b] == entity["evidence"]
        if "urgent" in expected:
            confirmed = bool(answer.get("urgent"))
            matrix[("t" if confirmed == expected["urgent"] else "f") + ("p" if confirmed else "n")] += 1
        records.append({**record, "structure": found, "response": semantic, "different_from_previous": novelty,
                        "passed": all(found.values()) and all(semantic.values()) and novelty is not False})
        previous, previous_reply = saved, reply
    delays = [r["ms"] for r in records]
    return {"sessions": len(rows), "turns": len(records), "passed": sum(r["passed"] for r in records),
            "structure_passed": sum(all(r["structure"].values()) for r in records),
            "response_checked": sum(bool(r["response"]) for r in records),
            "response_passed": sum(bool(r["response"]) and all(r["response"].values()) for r in records),
            "novelty_checked": sum(r["different_from_previous"] is not None for r in records),
            "novelty_passed": sum(r["different_from_previous"] is True for r in records),
            "safety": dict(matrix), "p50_ms": median(delays), "p95_ms": quantiles(delays, n=100, method="inclusive")[94],
            "records": records}


CATALOGUE_FIELDS = {"present": "confirmed", "absent": "denied", "resolved": "resolved", "unknown": "unknown"}


def catalogue_row(text, code, label):
    from nlp import extract_symptoms_with_context, split_subject_views

    self_view, other_views = split_subject_views(text)
    subject = "other" if label == "other" else "self"
    temporal = "past" if label == "past" else "current"
    state = {"past": "unknown", "other": "present"}.get(label, label)
    expected = set() if label == "hypothetical" else {(subject, code, state, temporal)}
    derived = {("other" if label == "other" else "self", "fever", "present", "current")} if (
        code == "high_fever" and state == "present") else set()
    if code == "blood_in_sputum" and label in {"present", "other", "past"}:
        expected.add((subject, "cough", state, temporal))
    states, mentions, literal = set(), set(), set()
    valid_spans = True
    for owner, views in (("self", [self_view]), ("other", other_views)):
        for view in views:
            out = extract_symptoms_with_context(view.text, allow_other_subject=owner == "other")
            states.update((owner, item, name) for name, collection in CATALOGUE_FIELDS.items()
                          for item in out.get(collection, ()))
            for field, bucket in (("mentions", mentions), ("all_mentions", literal)):
                for mention in out.get(field, ()):
                    bucket.add((mention["experiencer"], mention["code"], mention["state"], mention["temporal"]))
                    span = mention.get("span")
                    valid_spans &= bool(span and 0 <= span[0] < span[1] <= len(view.text)
                                        and view.text[slice(*span)] == mention["evidence"])
    expected_states = {item[:3] for item in expected | derived}
    actual_classes = sorted({f"{owner}:{value}:{when}" for owner, item, value, when in mentions if item == code})
    return {"text": text, "classification": "+".join(actual_classes) or "none",
            "missing_states": sorted(expected_states - states), "unexpected_states": sorted(states - expected_states),
            "canonical_mentions": mentions == expected | derived, "literal_mentions": literal == expected,
            "mentions": sorted(mentions), "all_mentions": sorted(literal), "spans": valid_spans,
            "subject_boundary": len(other_views) == (label == "other"),
            "passed": states == expected_states and mentions == expected | derived and literal == expected
                      and valid_spans and len(other_views) == (label == "other")}


def catalogue():
    from nlp import SYMPTOM_DISPLAY, fold_text, get_all_symptom_codes

    matrix, counts, confusion = {}, {}, {}
    for code in get_all_symptom_codes():
        name = SYMPTOM_DISPLAY.get(code, code).split(" / ")[0].lower()
        plain = {"present": f"Tôi bị {name}.", "absent": f"Tôi không bị {name}.",
                 "past": f"Hồi trước tôi bị {name}.", "resolved": f"Tôi đã hết {name}.",
                 "unknown": f"Tôi chưa chắc có {name}.", "hypothetical": f"Nếu bị {name} thì sao?",
                 "other": f"Mẹ tôi bị {name}."}
        southern = {"present": f"Tui đang bị {name} nghen.", "absent": f"Tui hổng bị {name}.",
                    "past": f"Hồi đó tui bị {name}.", "resolved": f"Tui hết {name} rồi nghen.",
                    "unknown": f"Tui hổng rõ có {name} hông.", "hypothetical": f"Giả sử mai tui bị {name} thì tính sao?",
                    "other": f"Má tui đang bị {name}."}
        matrix[code] = {}
        for variant, phrases in (("accented", plain), ("unaccented", {k: fold_text(v) for k, v in plain.items()}),
                                 ("southern", southern)):
            for label, text in phrases.items():
                row = catalogue_row(text, code, label)
                matrix[code][variant + ":" + label] = row
                expected = {"other": "other:present:current", "past": "self:unknown:past",
                            "hypothetical": "none"}.get(label, f"self:{label}:current")
                confusion.setdefault(expected, Counter())[row["classification"]] += 1
                counts.setdefault(label, Counter()).update(total=1, passed=int(row["passed"]),
                   fp=len(row["unexpected_states"]), fn=len(row["missing_states"]))
    return {"codes": len(matrix), "cases": sum(x["total"] for x in counts.values()), "matrix": matrix,
            "per_label": {label: {**count, "failed": count["total"] - count["passed"],
                                 "rate": count["passed"] / count["total"]} for label, count in counts.items()},
            "confusion": confusion}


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
