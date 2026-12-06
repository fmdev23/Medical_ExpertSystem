"""Evaluate selective diagnosis on previously unused DDXPlus test rows."""
import argparse
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from diagnosis import ARTIFACT, DEMO_ANCHORS, rank_scores
from diagnosis_data import (
    Case, DDX_SPLITS, DEMO_LABELS, SEED, ddx_archive, ddx_features, ddx_mapping,
    ddx_rows, fingerprint, load_dataset, sha256_file,
)
from diagnosis_training import (
    ARTIFACTS, atomic_output, evaluate_ddx, fit_variant, inputs, macro_f1, model_families,
)
from engine import run_inference


def unused_test_rows(dataset, *, seed=SEED + 101, excluded=(), per_label=100):
    """Reserve a fixed sample from the official test split after group exclusions."""
    seen = {case.group for part in dataset.splits.values() for case in part}
    seen.update(case.group for case in excluded)
    old_ids = {case.row_id for case in dataset.splits["test"]}
    old_ids.update(case.row_id for case in excluded)
    labels = {case.label for case in dataset.splits["train"]}
    rng = random.Random(seed)
    candidates, counts = defaultdict(list), Counter()
    with zipfile.ZipFile(ddx_archive()) as archive:
        evidence = json.loads(archive.read("release_evidences.json"))
        mapping = ddx_mapping(evidence)
        with ddx_rows(archive, DDX_SPLITS["test"]) as reader:
            for index, row in enumerate(reader, 1):
                label = row["PATHOLOGY"]
                if label not in labels or int(row["AGE"]) < 18 or f"test:{index}" in old_ids:
                    continue
                counts[label] += 1
                bucket = candidates[label]
                if len(bucket) < per_label + per_label // 2:
                    bucket.append((index, row))
                else:
                    slot = rng.randrange(counts[label])
                    if slot < len(bucket):
                        bucket[slot] = index, row
    fresh = []
    for label, bucket in sorted(candidates.items()):
        kept = 0
        for index, row in bucket:
            features, dialogue, partial, tokens = ddx_features(row, evidence, mapping)
            group = fingerprint([int(row["AGE"]), row["SEX"], tokens])
            if group in seen:
                continue
            seen.add(group)
            fresh.append(Case(f"test:{index}", group, features, label, partial, dialogue))
            kept += 1
            if kept == per_label:
                break
    return fresh


def candidate(train, tuning):
    estimator, choices = model_families()["logistic_regression"]
    x, y = inputs(train, augment=True)
    partial = [case for case in tuning if case.partial]
    truth = np.asarray([case.label for case in partial])
    variants = []
    for parameters in choices:
        model, _, notices = fit_variant(estimator, parameters, x, y)
        score = macro_f1(truth, model.predict([case.partial for case in partial]))
        variants.append((model, {"parameters": parameters, "tuning_partial_macro_f1": score, "warnings": notices}))
    best, config = max(variants, key=lambda entry: entry[1]["tuning_partial_macro_f1"])
    return best, config, [entry[1] for entry in variants]


def observe(cases, baseline, logistic, scope, field):
    features = [getattr(case, field) for case in cases]
    nb_ranks, nb_gaps = rank_scores(baseline, features)
    lr_ranks, lr_gaps = rank_scores(logistic, features)
    rules_scope = [DEMO_LABELS[label][0] for label in scope]
    observations = {"baseline": [], "logistic": [], "logistic_with_nb": [], "logistic_with_rules": []}
    for i, (case, fields) in enumerate(zip(cases, features)):
        signs = {key.removeprefix("symptom:") for key in fields}
        nb, lr = str(nb_ranks[i, 0]), str(lr_ranks[i, 0])
        if len(signs) < 2:
            continue
        if nb in scope and DEMO_ANCHORS[nb] & signs:
            observations["baseline"].append((nb, float(nb_gaps[i]), nb == case.label))
        if lr not in scope or not DEMO_ANCHORS[lr] & signs:
            continue
        item = (lr, float(lr_gaps[i]), lr == case.label)
        observations["logistic"].append(item)
        if nb == lr:
            observations["logistic_with_nb"].append(item)
        check = run_inference(sorted(signs), disease_scope=rules_scope)
        if check["results"] and check["results"][0]["disease"] == DEMO_LABELS[lr][0]:
            observations["logistic_with_rules"].append(item)
    return observations


def thresholds(observations):
    result = {}
    for label in sorted({label for label, _, _ in observations}):
        scores = [(gap, hit) for name, gap, hit in observations if name == label]
        for cut in sorted({0.0, *np.quantile([gap for gap, _ in scores], [.25, .5, .75, .9])}):
            selected = [hit for gap, hit in scores if gap >= cut]
            if len(selected) >= 12 and sum(selected) / len(selected) >= .9:
                result[label] = float(cut)
                break
    return result


def summarize(observations, policy, total):
    accepted = [(name, hit) for name, gap, hit in observations if name in policy and gap >= policy[name]]
    correct = sum(hit for _, hit in accepted)
    return {"total": total, "shown": len(accepted), "correct": correct, "coverage": len(accepted) / total,
            "accuracy_when_shown": correct / len(accepted) if accepted else None,
            "by_prediction": {name: {"shown": sum(n == name for n, _ in accepted),
                                     "correct": sum(hit for n, hit in accepted if n == name)}
                              for name in policy}}


def run(output=ARTIFACTS / "diagnosis_dialogue_study.json"):
    print("Reading DDXPlus baseline splits", flush=True)
    data = load_dataset("ddxplus")
    tune, calibrate = [], []
    for case in data.splits["validation"]:
        (tune if int(case.group[-1], 16) % 2 else calibrate).append(case)
    base = joblib.load(ARTIFACT)
    baseline = base["pipeline"]
    scope = base["policy"].keys()
    with threadpool_limits(limits=2):
        lr, config, trials = candidate(data.splits["train"], tune)
        calibration = observe(calibrate, baseline, lr, scope, "partial")
        policies = {key: thresholds(rows) for key, rows in calibration.items() if key != "baseline"}
        policies["baseline"] = {label: rule["margin"] for label, rule in base["policy"].items()}
        calibration_scores = {k: summarize(rows, policies[k], len(calibrate)) for k, rows in calibration.items()}
        print("Policies fixed from validation. Sampling unused official test rows.", flush=True)
        test = unused_test_rows(data)
        result = {"purpose": "synthetic dialogue-projection research",
                  "source": data.audit["source"], "source_sha256": data.audit["input_sha256"],
                  "baseline_sha256": sha256_file(ARTIFACT), "scope": sorted(scope),
                  "selection": {"logistic": config, "trials": trials, "tune_cases": len(tune),
                                "calibration_cases": len(calibrate), "policies": policies,
                                "calibration_results": calibration_scores},
                  "test": {"rows": len(test), "per_label": dict(Counter(c.label for c in test)),
                           "sample_sha256": fingerprint([c.row_id for c in test]), "results": {}}}
        for field in ("partial", "dialogue"):
            observed = observe(test, baseline, lr, scope, field)
            ranked = {}
            for name, model in (("baseline", baseline), ("logistic", lr)):
                scores = evaluate_ddx(model, test, field)
                ranked[name] = {key: scores[key] for key in ("rows", "accuracy", "macro_f1", "top_3_accuracy")}
            result["test"]["results"][field] = {"ranking": ranked,
                                                  "display": {k: summarize(rows, policies[k], len(test))
                                                              for k, rows in observed.items()}}
    with atomic_output(Path(output)) as temporary:
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    for field, measurements in result["test"]["results"].items():
        print(field, json.dumps(measurements["ranking"]), flush=True)
        for mode, row in measurements["display"].items():
            print(mode, {key: row[key] for key in ("shown", "correct", "coverage", "accuracy_when_shown")})
    return result


def run_matrix(output):
    """Compare the seven fixed matrix configurations on sparse, separate test rows."""
    report_path = ARTIFACTS / "experiments.json"
    experiment = json.loads(report_path.read_text("utf-8"))["datasets"]["ddxplus"]
    configurations = {row["model"]: row["selected_parameters"] for row in experiment["models"]}
    families = model_families()
    if configurations.keys() != families.keys():
        raise ValueError("Run the complete seven-model matrix before this comparison")
    data = load_dataset("ddxplus")
    test = unused_test_rows(data)
    validation = data.splits["validation"]
    base = joblib.load(ARTIFACT)
    scope = base["policy"]

    def observe_partial(model, cases):
        ranks, gaps = rank_scores(model, [case.partial for case in cases])
        observed = []
        for case, order, gap in zip(cases, ranks, gaps):
            label = str(order[0])
            signs = {key.removeprefix("symptom:") for key in case.partial}
            if len(signs) >= 2 and label in scope and DEMO_ANCHORS[label] & signs:
                observed.append((label, float(gap), label == case.label))
        return observed

    result = {"scope": "DDXPlus synthetic sparse inputs, no clinical validation",
              "matrix_report_sha256": sha256_file(report_path), "model_sha256": sha256_file(ARTIFACT),
              "source_sha256": data.audit["input_sha256"], "display_labels": sorted(scope),
              "validation_rows": len(validation), "test_rows": len(test),
              "test_sample_sha256": fingerprint([c.row_id for c in test]), "models": {}}
    x, y = inputs(data.splits["train"], augment=True)
    with threadpool_limits(limits=2):
        for name, (estimator, _) in families.items():
            print(f"[sparse] {name}", flush=True)
            model, _, notices = fit_variant(estimator, configurations[name], x, y)
            calibrated = observe_partial(model, validation)
            policy = thresholds(calibrated)
            evaluation = evaluate_ddx(model, test, "partial")
            result["models"][name] = {
                "parameters": configurations[name], "warnings": notices, "thresholds": policy,
                "ranking": {key: evaluation[key] for key in ("rows", "macro_f1", "top_3_accuracy")},
                "validation_display": summarize(calibrated, policy, len(validation)),
                "test_display": summarize(observe_partial(model, test), policy, len(test)),
            }
        result["deployed_policy"] = summarize(observe_partial(base["pipeline"], test),
                                               {key: value["margin"] for key, value in scope.items()}, len(test))
    with atomic_output(output) as temporary:
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps({name: row["test_display"] for name, row in result["models"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", action="store_true", help="Compare all seven DDXPlus configurations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.matrix:
        run_matrix(args.output or ARTIFACTS / "diagnosis_sparse_matrix.json")
    else:
        run(args.output or ARTIFACTS / "diagnosis_dialogue_study.json")
