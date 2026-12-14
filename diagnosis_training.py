"""Fit and evaluate each plan C combination independently."""
import csv
import json
import os
import platform
import tempfile
import time
import warnings
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from diagnosis_data import DEMO_LABELS, ROOT, SEED, fingerprint, load_dataset, read_manifest, sha256_file
from diagnosis import DEMO_ANCHORS, TASK, rank_scores


ARTIFACTS = ROOT / "artifacts"
RESEARCH_ARTIFACTS = ARTIFACTS / "diagnosis-research"
# Phạm vi ba nhãn cho phép thử đối chiếu lịch sử.
WEB_DDX_LABELS = ("Bronchitis", "GERD", "Influenza")


def model_families():
    return {
        "logistic_regression": (LogisticRegression(max_iter=300, random_state=SEED),
                                [{"C": 0.5}, {"C": 2.0}]),
        "bernoulli_nb": (BernoulliNB(), [{"alpha": 0.5}, {"alpha": 1.0}]),
        "linear_svm": (LinearSVC(dual="auto", max_iter=4000, random_state=SEED),
                       [{"C": 0.1}, {"C": 1.0}]),
        "random_forest": (RandomForestClassifier(n_estimators=80, min_samples_leaf=2,
                                                  n_jobs=2, random_state=SEED),
                          [{"max_depth": 14}, {"max_depth": 26}]),
        "mlp": (MLPClassifier(max_iter=110, batch_size=128, tol=0.001, n_iter_no_change=10,
                              random_state=SEED),
                [{"hidden_layer_sizes": (48, 24)}, {"hidden_layer_sizes": (64, 32)}]),
        "extra_trees": (ExtraTreesClassifier(n_estimators=80, min_samples_leaf=2,
                                             n_jobs=2, random_state=SEED),
                        [{"max_depth": 14}, {"max_depth": 26}]),
        "decision_tree": (DecisionTreeClassifier(min_samples_leaf=3, random_state=SEED),
                          [{"max_depth": 12}, {"max_depth": 24}]),
    }


def inputs(cases, *, augment=False):
    x, y = [], []
    for case in cases:
        x.append(case.features)
        y.append(case.label)
        if augment:
            for observation in (case.partial, case.dialogue):
                if observation and observation != case.features:
                    if observation is case.dialogue and observation == case.partial:
                        continue
                    x.append(observation)
                    y.append(case.label)
    return x, np.asarray(y)


def macro_f1(actual, predicted):
    return float(f1_score(actual, predicted, average="macro", zero_division=0))


def metrics(actual, predicted, labels=None):
    if labels is not None:
        labels = list(labels)
    result = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "class_report": classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0),
        "rows": len(actual),
    }
    if actual.ndim == 2:
        result["accuracy_definition"] = "exact match of both binary labels"
        result["confusion_by_target"] = [
            confusion_matrix(actual[:, i], predicted[:, i], labels=[0, 1]).tolist()
            for i in range(actual.shape[1])
        ]
    else:
        if labels is None:
            labels = np.unique(actual).tolist()
        result["class_order"] = labels
        result["confusion_matrix"] = confusion_matrix(actual, predicted, labels=labels).tolist()
    return result


def fit_variant(estimator, parameters, x, y):
    estimator = clone(estimator).set_params(**parameters)
    if y.ndim == 2:
        estimator = MultiOutputClassifier(estimator)
    pipeline = make_pipeline(DictVectorizer(dtype=np.float32), estimator)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        pipeline.fit(x, y)
    return pipeline, time.perf_counter() - start, sorted({str(w.message) for w in captured})


def choose_variant(family, train, validation, *, augment=False):
    estimator, choices = family
    x, y = inputs(train, augment=augment)
    vx, vy = inputs(validation)
    best = None
    trials = []
    for parameters in choices:
        model, seconds, notices = fit_variant(estimator, parameters, x, y)
        score = macro_f1(vy, model.predict(vx))
        trial = {"parameters": parameters, "macro_f1": score, "fit_seconds": seconds, "warnings": notices}
        trials.append(trial)
        if best is None or score > best[1]["macro_f1"]:
            best = model, trial
    model, choice = best
    return model, choice, trials


def grouped_folds(cases, n_splits, seed):
    strata = np.asarray([str(case.label) for case in cases])
    groups = np.asarray([case.group for case in cases])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(cases)), strata, groups):
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Patient groups overlap across folds")
        yield train, test


def inner_validation(cases, seed):
    labels = {case.label for case in cases}
    for train, validation in grouped_folds(cases, 4, seed):
        train_rows = [cases[i] for i in train]
        validation_rows = [cases[i] for i in validation]
        if {row.label for row in train_rows} == labels == {row.label for row in validation_rows}:
            return train_rows, validation_rows
    raise ValueError("No group-disjoint inner validation split with all labels")


def mistakes(cases, predicted):
    errors = []
    for case, value in zip(cases, predicted.tolist()):
        target = list(case.label) if isinstance(case.label, tuple) else case.label
        if target != value:
            errors.append({"row_id": case.row_id, "expected": target, "predicted": value})
    return {"count": len(errors), "examples": errors[:30]}


def dummy_predictions(train, test):
    _, y = inputs(train)
    if y.ndim == 2:
        majority = [Counter(y[:, col]).most_common(1)[0][0] for col in range(y.shape[1])]
        return np.tile(majority, (len(test), 1))
    classifier = DummyClassifier(strategy="most_frequent")
    classifier.fit(np.zeros((len(y), 1)), y)
    return classifier.predict(np.zeros((len(test), 1)))


def evaluate_ddx(model, cases, field):
    selected = [case for case in cases if getattr(case, field)]
    if not selected:
        return {"rows": 0, "available_fraction": 0.0}
    x = [getattr(case, field) for case in selected]
    y = np.asarray([case.label for case in selected])
    prediction = model.predict(x)
    result = metrics(y, prediction, model.classes_)
    ranks, _ = rank_scores(model, x)
    result["top_3_accuracy"] = float(np.mean(np.any(ranks[:, :3] == y[:, None], axis=1)))
    result["available_fraction"] = len(selected) / len(cases)
    result["errors"] = mistakes(selected, prediction)
    return result


def policy_inputs(model, cases):
    ranks, gaps = rank_scores(model, [case.dialogue for case in cases])
    for case, labels, gap in zip(cases, ranks, gaps):
        label = str(labels[0])
        symptoms = {feature.removeprefix("symptom:") for feature in case.dialogue}
        if len(symptoms) >= 2 and DEMO_ANCHORS.get(label, set()) & symptoms:
            yield label, float(gap), case.label == label


def select_demo_policy(model, validation):
    candidates = list(policy_inputs(model, validation))
    thresholds = {}
    for label in DEMO_LABELS:
        rows = [(gap, correct) for name, gap, correct in candidates if name == label]
        if len(rows) < 20:
            continue
        cuts = sorted({0.0, *np.quantile([gap for gap, _ in rows], [0.25, 0.5, 0.75, 0.9]).tolist()})
        for cut in cuts:
            accepted = [correct for gap, correct in rows if gap >= cut]
            if len(accepted) >= 20 and np.mean(accepted) >= 0.75:
                thresholds[label] = {"margin": cut, "validation_accepted": len(accepted),
                                     "validation_accuracy": float(np.mean(accepted))}
                break
    return thresholds


def evaluate_policy(model, cases, policy):
    decisions = {label: [] for label in policy}
    for label, gap, correct in policy_inputs(model, cases):
        if label in policy and gap >= policy[label]["margin"]:
            decisions[label].append(correct)
    accepted = [correct for rows in decisions.values() for correct in rows]
    return {"rows": len(cases), "accepted": len(accepted), "coverage": len(accepted) / len(cases),
            "accuracy_when_shown": float(np.mean(accepted)) if accepted else None,
            "per_label": {label: {"shown": len(rows),
                                  "accuracy_when_shown": float(np.mean(rows)) if rows else None}
                          for label, rows in decisions.items()}}


def rules_baseline(cases):
    from engine import run_inference
    predictions, expected = [], []
    labels = {code: label for label, (code, _) in DEMO_LABELS.items()}
    for case in cases:
        if case.label not in DEMO_LABELS:
            continue
        signs = [feature.removeprefix("symptom:") for feature in case.dialogue]
        result = run_inference(signs, disease_scope=list(labels), profile={})["results"]
        predictions.append(labels.get(result[0]["disease"], "abstained") if result else "abstained")
        expected.append(case.label)
    if not expected:
        return None
    return {"scope": "test cases with comparable labels and projected evidence",
            "rows": len(expected), "coverage": sum(x != "abstained" for x in predictions) / len(expected),
            "accuracy_with_abstentions_as_errors": float(accuracy_score(expected, predictions))}


def ddx_study_roles(splits):
    train, validation, test = (splits[role] for role in ("train", "validation", "test"))

    def keys(cases):
        return ({case.row_id for case in cases}, {case.group for case in cases},
                {fingerprint(case.features) for case in cases})

    train_ids, train_groups, train_vectors = keys(train)
    tuning, calibration = [], []
    validation_groups = {}
    for case in validation:
        vector = fingerprint(case.features)
        if case.row_id in train_ids or case.group in train_groups or vector in train_vectors:
            continue
        role = int(vector[-1], 16) % 2
        if validation_groups.setdefault(case.group, role) != role:
            raise ValueError("DDXPlus group maps to different validation roles")
        (tuning if role else calibration).append(case)
    used_ids, used_groups, used_vectors = keys(train + tuning + calibration)
    final_test = [case for case in test if case.row_id not in used_ids and case.group not in used_groups
                  and fingerprint(case.features) not in used_vectors]
    roles = {"train": train, "tuning": tuning, "calibration": calibration, "test": final_test}
    if not all(roles.values()):
        raise ValueError("DDXPlus needs nonempty train, tuning, calibration and test roles")
    return roles


def run_ddx(dataset, families):
    roles = ddx_study_roles(dataset.splits)
    train, tuning, calibration_cases, test = (roles[name] for name in ("train", "tuning", "calibration", "test"))
    fitted = {}
    results = []
    for name, family in families.items():
        print(f"[ddxplus] {name}: fitting", flush=True)
        model, choice, trials = choose_variant(family, train, tuning, augment=True)
        fitted[name] = model
        partial_validation = evaluate_ddx(model, tuning, "partial")
        results.append({"model": name, "validation_macro_f1": choice["macro_f1"],
                        "partial_validation_macro_f1": partial_validation.get("macro_f1"),
                        "selected_parameters": choice["parameters"], "fit_seconds": sum(t["fit_seconds"] for t in trials),
                        "validation_trials": trials})
        print(f"[ddxplus] {name}: validation macro-F1 {choice['macro_f1']:.4f}", flush=True)
    winner = max(results, key=lambda item: item["validation_macro_f1"])["model"]
    best_model = fitted[winner]
    calibration = select_demo_policy(best_model, calibration_cases)
    policy = {label: calibration[label] for label in WEB_DDX_LABELS if label in calibration}
    policy_report = evaluate_policy(best_model, test, policy)
    for result in results:
        model = fitted[result["model"]]
        result["test"] = evaluate_ddx(model, test, "features")
        result["partial_test"] = evaluate_ddx(model, test, "partial")
        result["chat_projection_test"] = evaluate_ddx(model, test, "dialogue")
    _, targets = inputs(test)
    baseline = metrics(targets, dummy_predictions(train, test), best_model.classes_)
    report = {"selected_model": winner, "selection": "full-evidence Macro-F1 on the tuning role",
              "models": results, "majority_baseline": baseline, "existing_rules_baseline": rules_baseline(test),
              "roles": {name: {"rows": len(cases), "ids_sha256": fingerprint([case.row_id for case in cases]),
                               "groups_sha256": fingerprint(sorted({case.group for case in cases}))}
                        for name, cases in roles.items()},
              "demo_policy": {"scope": "research_only", "validation_thresholds": policy, "test": policy_report,
                              "minimum_validation_examples_per_label": 20,
                              "minimum_validation_accuracy_when_shown": 0.75,
                              "allowed_labels": WEB_DDX_LABELS, "enabled_labels": sorted(policy)}}
    return report, {"pipeline": best_model, "policy": policy,
                    "symptoms": dataset.audit["mapped_symptoms"], "source": dataset.audit["source"]}


def run_grouped(dataset, families):
    cases = dataset.splits["all"]
    _, targets = inputs(cases)
    folds = []
    baseline = np.empty_like(targets)
    for index, (train_indices, test_indices) in enumerate(grouped_folds(cases, 5, SEED)):
        outer_train = [cases[i] for i in train_indices]
        test = [cases[i] for i in test_indices]
        train, validation = inner_validation(outer_train, SEED + index)
        baseline[test_indices] = dummy_predictions(outer_train, test)
        folds.append((outer_train, train, validation, test, test_indices))
    results = []
    for name, family in families.items():
        print(f"[{dataset.id}] {name}: five grouped folds", flush=True)
        predicted = np.empty_like(targets)
        records = []
        for index, (outer_train, train, validation, test, test_indices) in enumerate(folds):
            _, choice, trials = choose_variant(family, train, validation)
            x, y = inputs(outer_train)
            model, fit_seconds, notices = fit_variant(family[0], choice["parameters"], x, y)
            tx, ty = inputs(test)
            observed = model.predict(tx)
            predicted[test_indices] = observed
            records.append({"fold": index + 1, "validation_macro_f1": choice["macro_f1"],
                            "selected_parameters": choice["parameters"], "validation_trials": trials,
                            "fit_seconds": fit_seconds, "warnings": notices,
                            "macro_f1": macro_f1(ty, observed), "accuracy": float(accuracy_score(ty, observed)),
                            "rows": {"train": len(train), "validation": len(validation), "test": len(test)}})
        score = float(np.mean([row["validation_macro_f1"] for row in records]))
        result = metrics(targets, predicted)
        result["errors"] = mistakes(cases, predicted)
        results.append({"model": name, "validation_macro_f1": score, "folds": records,
                        "fit_seconds": sum(r["fit_seconds"] + sum(t["fit_seconds"] for t in r["validation_trials"])
                                           for r in records),
                        "test": result, "fold_macro_f1_std": float(np.std([r["macro_f1"] for r in records]))})
    winner = max(results, key=lambda item: item["validation_macro_f1"])["model"]
    train, validation = inner_validation(cases, SEED)
    _, choice, _ = choose_variant(families[winner], train, validation)
    x, y = inputs(cases)
    final_model, _, notices = fit_variant(families[winner][0], choice["parameters"], x, y)
    return {
        "selected_model": winner, "selection": "mean inner validation macro-F1",
        "evaluation": "out-of-fold predictions across five stratified group folds",
        "folds": [{"fold": index + 1, "test_ids_sha256": fingerprint([case.row_id for case in fold[3]]),
                   "test_groups": len({case.group for case in fold[3]})} for index, fold in enumerate(folds)],
        "models": results, "majority_baseline": metrics(targets, baseline),
        "saved_model_parameters": choice["parameters"], "saved_model_warnings": notices,
    }, {"pipeline": final_model, "policy": {}}


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = path.with_name(os.path.basename(stream.name))
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_study(output_dir=RESEARCH_ARTIFACTS):
    output_dir = Path(output_dir).resolve()
    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()
    manifest = read_manifest()
    expected = [entry["id"] for entry in manifest["datasets"]]
    targets = ["experiments.csv", "experiments.json", *(f"{name}_best.joblib" for name in expected)]
    if any((output_dir / name).exists() for name in targets):
        raise FileExistsError("Choose a new output directory to preserve existing research files")
    declared = [entry["id"] for entry in manifest["models"]]
    families = model_families()
    requirements = manifest["academic_requirements"]
    if len(set(expected)) != len(expected) or len(expected) < requirements["minimum_datasets"]:
        raise ValueError("Plan C requires at least three distinct sources")
    if len(declared) < requirements["minimum_model_families"] or declared != list(families):
        raise ValueError("Plan C requires at least five implemented families on every dataset")
    combinations = len(expected) * len(families)
    source_files = ("train.py", "diagnosis_training.py", "diagnosis_data.py", "diagnosis.py",
                    "data/datasets.json", "requirements.txt")
    print(f"[run] {started_at.isoformat()} | {platform.system()} CPU | "
          f"Python {platform.python_version()} | scikit-learn {sklearn.__version__}", flush=True)
    print(f"[run] {len(expected)} datasets x {len(families)} models = {combinations} experiments | seed {SEED}", flush=True)
    data = {}
    for dataset_id in expected:
        print(f"[data] validating {dataset_id}", flush=True)
        data[dataset_id] = load_dataset(dataset_id)
        counts = ", ".join(f"{split}={len(cases)}" for split, cases in data[dataset_id].splits.items())
        print(f"[data] {dataset_id}: verified source files | {counts}", flush=True)
    study = {"task": TASK, "seed": SEED, "clinical_validation": False,
             "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                          "numpy": np.__version__, "joblib": joblib.__version__},
             "datasets": {}, "required_combinations": combinations,
             "run": {"device": "CPU", "system": platform.system(), "started_at_utc": started_at.isoformat(),
                     "code_sha256": {name: sha256_file(ROOT / name) for name in source_files}}}
    # Run the small datasets first. All three sources are validated before fitting.
    with threadpool_limits(limits=2):
        for dataset_id in sorted(expected, key=lambda key: key == "ddxplus"):
            dataset = data[dataset_id]
            runner = run_ddx if dataset_id == "ddxplus" else run_grouped
            details, bundle = runner(dataset, families)
            path = output_dir / f"{dataset_id}_best.joblib"
            identity = fingerprint([dataset.audit["input_sha256"], details["selected_model"], SEED,
                                    details.get("roles"), details.get("saved_model_parameters")])
            bundle.update(task=TASK, dataset=dataset_id, model=details["selected_model"], run_id=identity)
            with atomic_output(path) as temporary:
                joblib.dump(bundle, temporary, compress=3)
            study["datasets"][dataset_id] = {
                "audit": dataset.audit, "artifact": path.name, "run_id": identity, **details,
            }
            for result in details["models"]:
                print(f"[result] {dataset_id}/{result['model']} | "
                      f"validation F1={result['validation_macro_f1']:.4f} | "
                      f"evaluation F1={result['test']['macro_f1']:.4f} | "
                      f"fit={result['fit_seconds']:.2f}s", flush=True)
            print(f"[saved] {dataset_id}: {details['selected_model']} -> {path.name}", flush=True)
    study["completed_combinations"] = sum(len(d["models"]) for d in study["datasets"].values())
    with atomic_output(output_dir / "experiments.csv") as temporary, temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "model", "validation_macro_f1", "test_accuracy", "test_macro_f1",
                         "test_top_3", "partial_test_macro_f1", "fit_seconds", "selected"])
        for dataset_id, details in study["datasets"].items():
            for row in details["models"]:
                writer.writerow([dataset_id, row["model"], row["validation_macro_f1"], row["test"]["accuracy"],
                                 row["test"]["macro_f1"], row["test"].get("top_3_accuracy"),
                                 row.get("partial_test", {}).get("macro_f1"), row["fit_seconds"],
                                 row["model"] == details["selected_model"]])
    study["run"].update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=round(time.perf_counter() - start, 3))
    with atomic_output(output_dir / "experiments.json") as temporary:
        temporary.write_text(json.dumps(study, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")
    return study
