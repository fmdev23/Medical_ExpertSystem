"""So sánh đầu vào DDXPlus đầy đủ, dữ kiện thưa và hội thoại đi qua Flask."""
import argparse
import json
import os
import platform
import random
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import sklearn
from threadpoolctl import threadpool_limits

from chatbot import contextual_assessment
from conversation import merge_facts, new_conversation
from diagnosis import ARTIFACT, DEMO_ANCHORS, rank_scores
from diagnosis_data import Case, DEMO_LABELS, SEED, ddx_archive, fingerprint, load_dataset, sha256_file
from diagnosis_training import atomic_output, evaluate_ddx
from nlp import SYMPTOM_DISPLAY, extract_symptoms_with_context
from safety import assess_safety
from scripts.compare_diagnosis import candidate, thresholds, unused_test_rows


TEST_SEED = SEED + 202
LABEL_BY_DISEASE = {item[0]: label for label, item in DEMO_LABELS.items()}
DEPTHS = ("full", "mapped", "one", "two", "three", "four_plus")


def project(case, depth):
    if depth == "full":
        return case.features
    ordered = list(case.partial) + [key for key in sorted(case.dialogue) if key not in case.partial]
    if depth == "mapped":
        return dict.fromkeys(ordered, 1)
    number = {"one": 1, "two": 2, "three": 3, "four_plus": 4}[depth]
    if len(ordered) < number:
        return {}
    return dict.fromkeys(ordered[:number] if number < 4 else ordered, 1)


def signs(features):
    return {key.removeprefix("symptom:") for key in features if key.startswith("symptom:")}


def rule_observation(codes, scopes):
    conv = new_conversation()
    conv["profile"]["age_group"] = "adult"
    merge_facts(conv, {"confirmed": sorted(codes)})
    urgent = assess_safety("", conv)["urgent"]
    result = contextual_assessment(conv) if not urgent else None
    first = (result["results"][0]["disease"] if result and result["results"] else None)
    return (first, LABEL_BY_DISEASE.get(first), urgent,
            bool(result and result.get("priority")), scopes & codes)


def model_observation(model, cases, features, observations, allowed):
    ranks, gaps = rank_scores(model, features)
    results = []
    for case, ranked, gap, (_, _, urgent, priority, known) in zip(cases, ranks, gaps, observations):
        label = str(ranked[0])
        eligible = (len(known) >= 2 and not urgent and not priority and label in allowed
                    and bool(known & DEMO_ANCHORS[label]))
        results.append((label, float(gap), label == case.label) if eligible else None)
    return results


def choose(item, policy):
    return item[0] if item and item[0] in policy and item[1] >= policy[item[0]] else None


def display_metrics(cases, predictions):
    rows = len(cases)
    shown = sum(p is not None for p in predictions)
    correct = sum(p == c.label for c, p in zip(cases, predictions))
    outside = sum(c.label not in LABEL_BY_DISEASE.values() for c in cases)
    outside_shown = sum(c.label not in LABEL_BY_DISEASE.values() and p is not None
                        for c, p in zip(cases, predictions))
    return {"rows": rows, "shown": shown, "correct": correct, "coverage": shown / rows if rows else None,
            "accuracy_when_shown": correct / shown if shown else None, "outside_rows": outside,
            "outside_shown": outside_shown, "outside_acceptance_rate": outside_shown / outside if outside else None}


def split_info(cases):
    return {"rows": len(cases), "row_id_sha256": fingerprint([c.row_id for c in cases]),
            "group_sha256": fingerprint(sorted(c.group for c in cases)),
            "labels": dict(Counter(c.label for c in cases))}


def write_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf-8")


def dialogue_tests(test, sample_size, model, known):
    from app import app
    from test_app import unpack

    rng = random.Random(TEST_SEED)
    sample = []
    for inside in (True, False):
        pool = [case for case in test if case.dialogue and (case.label in LABEL_BY_DISEASE.values()) == inside]
        sample.extend(rng.sample(pool, min(len(pool), sample_size // 2)))
    result = {}
    errors = []
    with TemporaryDirectory(prefix="yai-phase2-mapped-") as folder, patch.dict(
            app.config, TESTING=True, STORE_PATH=str(Path(folder) / "mapped.sqlite3")):
        client = app.test_client()
        for depth in DEPTHS[1:]:
            totals = Counter()
            cases, actual, canonical = [], [], []
            nb_display, nb_reference = [], []
            for case in sample:
                fields = project(case, depth)
                if not fields:
                    continue
                cases.append(case)
                expected = signs(fields)
                _, reference, urgent, _, _ = rule_observation(expected, known)
                canonical.append(reference)
                client.post("/api/reset")
                client.post("/api/chat", json={"message": "Tôi đã đủ 18 tuổi."})
                words = [f"Tôi bị {SYMPTOM_DISPLAY[code].split(' / ')[0].lower()}." for code in sorted(expected)]
                parts = [" ".join(words[:2]), " ".join(words[2:])] if len(words) > 2 else [" ".join(words)]
                parsed = {code for part in parts for code in extract_symptoms_with_context(part)["confirmed"]}
                for part in parts:
                    turn = client.post("/api/chat", json={"message": part})
                    if turn.status_code != 200:
                        raise RuntimeError(f"{case.row_id}: HTTP {turn.status_code}")
                answer = unpack(turn)
                profile = client.get("/api/case").json
                saved = {code for code, fact in profile["facts"].items() if fact["state"] == "present"}
                ranked = answer["results"]
                actual.append(LABEL_BY_DISEASE.get(ranked[0]["disease"]) if ranked else None)
                nb_display.append(actual[-1] if answer["processing"]["diagnosis"].get("model_agreement") else None)
                rule, _, risk, priority, codes = rule_observation(expected, known)
                baseline_model = model_observation(model["pipeline"], [case], [fields],
                                                   [(rule, reference, risk, priority, codes)], model["policy"])[0]
                match = choose(baseline_model, {label: item["margin"] for label, item in model["policy"].items()})
                nb_reference.append(match if match == reference else None)
                totals["parser_exact"] += parsed == expected
                totals["stored_facts_exact"] += saved == expected
                totals["storage_differs_from_parser"] += saved != parsed
                totals["safety_agreement"] += answer["urgent"] == urgent
                totals["decision_agreement"] += actual[-1] == reference
                totals["nb_agreement_equal"] += nb_display[-1] == nb_reference[-1]
                if saved != expected or actual[-1] != reference or answer["urgent"] != urgent:
                    errors.append({"row_id": case.row_id, "depth": depth, "expected": sorted(expected),
                                   "parsed": sorted(parsed), "saved": sorted(saved), "safety_code": urgent,
                                   "safety_text": answer["urgent"], "code_ranking": reference, "text_ranking": actual[-1]})
            result[depth] = {**totals, "eligible": len(cases), "unavailable": len(sample) - len(cases),
                             "code_display": display_metrics(cases, canonical), "text_display": display_metrics(cases, actual),
                             "code_nb_corroboration": display_metrics(cases, nb_reference),
                             "text_nb_corroboration": display_metrics(cases, nb_display)}
    return {"sample": split_info(sample), "results": result, "mismatches": errors}


def run(out, text_samples):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("split.json", "metrics.json", "lr-research.joblib")):
        raise FileExistsError(out)
    os.environ.update(DIAGNOSIS_MODEL="auto", CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false")
    dataset = load_dataset("ddxplus")
    training = dataset.splits["train"]
    tuning, calibration = ([], [])
    for case in dataset.splits["validation"]:
        (tuning if int(case.group[-1], 16) % 2 else calibration).append(case)
    bundle = joblib.load(ARTIFACT)
    nb = bundle["pipeline"]
    known = set(bundle["symptoms"])
    allowed = set(bundle["policy"])
    nb_policy = {label: item["margin"] for label, item in bundle["policy"].items()}
    print("Huấn luyện ứng viên Logistic Regression trên split train đã lưu.", flush=True)
    lr, selected, trials = candidate(training, tuning)
    calibration = [case for case in calibration if case.partial]
    values = [case.partial for case in calibration]
    observations = [rule_observation(signs(v), known) for v in values]
    lr_val = [item for item in model_observation(lr, calibration, values, observations, allowed) if item]
    lr_rule_val = [item for item, (_, label, *_) in zip(
        model_observation(lr, calibration, values, observations, allowed), observations) if item and item[0] == label]
    policies = {"bnb_gate": nb_policy, "lr_gate": thresholds(lr_val), "kb_lr_agreement": thresholds(lr_rule_val)}
    with atomic_output(out / "lr-research.joblib") as temporary:
        joblib.dump({"pipeline": lr, "selection": selected, "policies": policies,
                     "train": split_info(training), "seed": SEED, "sklearn": sklearn.__version__}, temporary, compress=3)
    print("Đã cố định policy từ validation. Đang kiểm tra ID và nhóm DDXPlus.", flush=True)
    previous = unused_test_rows(dataset)
    test = unused_test_rows(dataset, seed=TEST_SEED, excluded=previous, per_label=40)
    excluded = [*previous, *(case for part in dataset.splits.values() for case in part)]
    assert not {case.row_id for case in test} & {case.row_id for case in excluded}
    assert not {case.group for case in test} & {case.group for case in excluded}
    assert not {case.group for case in tuning} & {case.group for case in calibration}
    split = {"train": split_info(training), "tune": split_info(tuning), "calibrate": split_info(calibration),
             "excluded_historical_sparse": split_info(previous), "test": split_info(test),
             "test_rows": [[case.row_id, case.group, case.label] for case in test]}
    write_json(out / "split.json", split)
    results = {}
    for depth in DEPTHS:
        picked = [(case, project(case, depth)) for case in test]
        cases = [case for case, features in picked if features]
        values = [features for _, features in picked if features]
        mapped = [signs(features) for features in values]
        observed = [rule_observation(codes, known) for codes in mapped]
        rules = [label for _, label, *_ in observed]
        bnb = [choose(item, nb_policy) for item in model_observation(nb, cases, values, observed, allowed)]
        logistic = model_observation(lr, cases, values, observed, allowed)
        modes = {"knowledge_base": rules, "bnb_gate": bnb,
                 "lr_gate": [choose(item, policies["lr_gate"]) for item in logistic],
                 "kb_nb_agreement": [p if p == rule else None for p, rule in zip(bnb, rules)],
                 "kb_lr_agreement": [choose(item, policies["kb_lr_agreement"]) if item and item[0] == rule else None
                                     for item, rule in zip(logistic, rules)]}
        ranked_cases = [Case(case.row_id, case.group, features, case.label) for case, features in zip(cases, values)]
        ranks = {name: evaluate_ddx(model, ranked_cases, "features") for name, model in (("bnb", nb), ("lr", lr))}
        results[depth] = {"ranking": {name: {key: value for key, value in stats.items() if key not in {"errors", "class_report"}}
                                      for name, stats in ranks.items()},
                          "display": {name: display_metrics(cases, guesses) for name, guesses in modes.items()},
                          "excluded_missing_depth": len(test) - len(cases), "no_mapped_features": sum(not codes for codes in mapped),
                          "safety_urgent": sum(row[2] for row in observed), "priority": sum(row[3] for row in observed),
                          "kb_without_ddx_equivalent": sum(first is not None and label is None for first, label, *_ in observed)}
    dialogue = dialogue_tests(test, text_samples, bundle, known)
    report = {"source": dataset.audit["source"], "source_sha256": sha256_file(ddx_archive()),
              "baseline_checkpoint_sha256": sha256_file(ARTIFACT),
              "research_checkpoint_sha256": sha256_file(out / "lr-research.joblib"),
              "seeds": {"training": SEED, "test": TEST_SEED},
              "scope": sorted(allowed), "selection": {"chosen": selected, "trials": trials, "policies": policies},
              "run_utc": datetime.now(timezone.utc).isoformat(),
              "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                          "flask": version("flask"), "sklearn": sklearn.__version__},
              "split": {key: value for key, value in split.items() if key != "test_rows"},
              "results": results, "paired_dialogue": dialogue}
    write_json(out / "metrics.json", report)
    print(f"Đã ghi kết quả suy luận cho {len(test)} ca DDXPlus và {dialogue['sample']['rows']} ca đối chiếu hội thoại.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dialogue-sample", type=int, default=144)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output, args.dialogue_sample)
