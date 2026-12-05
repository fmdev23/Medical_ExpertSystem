"""Train research models separately from the active Y-AI checkpoints."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from assertion_model import STATES, context_key, read_patterns
from nlp import SYMPTOM_KEYWORDS_RAW, extract_symptoms_with_context, fold_text, symptom_language_candidates
from symptom_ranking import NON_REPORT, index, rank_candidates
from scripts.benchmark_nlp_v2 import FIXTURE, ROOT, read_cases


SEED = 42


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scores(gold, prediction, labels):
    return {"rows": len(gold), "accuracy": float(accuracy_score(gold, prediction)),
            "macro_f1": float(f1_score(gold, prediction, labels=labels, average="macro", zero_division=0)),
            "confusion": confusion_matrix(gold, prediction, labels=labels).tolist(), "labels": labels}


def vectorizer(mode):
    if mode == "word":
        return TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)


def fit_models(parts, variants, labels, folder, prefix):
    checks = {}
    for name, (mode, classifier) in variants.items():
        started = perf_counter()
        pipeline = make_pipeline(vectorizer(mode), classifier)
        pipeline.fit(*parts["train"])
        elapsed = perf_counter() - started
        file = folder / f"{prefix}-{name}.joblib"
        joblib.dump(pipeline, file, compress=3)
        measurements = {split: scores(y, pipeline.predict(x), labels)
                        for split, (x, y) in parts.items() if split != "train"}
        checks[name] = {**measurements, "fit_seconds": elapsed, "sha256": sha(file), "artifact": file.name,
                        "parameters": classifier.get_params()}
        if hasattr(pipeline, "predict_proba"):
            validation_x, validation_y = parts["validation"]
            probabilities = pipeline.predict_proba(validation_x)
            ranked = np.argmax(probabilities, axis=1)
            maximum = probabilities.max(axis=1)
            predicted = pipeline.classes_[ranked]
            # Reliability of top-class scores on validation, in fixed equal-width bins.
            bins = np.minimum(9, (maximum * 10).astype(int))
            ece = sum(np.sum(bins == j) * abs(maximum[bins == j].mean() -
                      np.mean(predicted[bins == j] == np.asarray(validation_y)[bins == j]))
                      for j in range(10) if np.any(bins == j)) / len(validation_y)
            selected = maximum >= .70
            checks[name]["validation_calibration"] = {"ece_10": float(ece), "coverage_at_0_70": float(np.mean(selected)),
                "accuracy_at_0_70": float(np.mean(predicted[selected] == np.asarray(validation_y)[selected]))
                if np.any(selected) else None}
    return checks


def assertion_parts():
    rows = read_patterns(ROOT / "data/assertion_patterns.jsonl")
    return {split: ([context_key(r["context"]) for r in rows if r["split"] == split],
                    [r["state"] for r in rows if r["split"] == split])
            for split in ("train", "validation", "test")}


def rule_assertions(parts):
    expected_fields = ("confirmed", "denied", "resolved", "unknown")
    names = ("present", "absent", "resolved", "unknown")
    results = {}
    for split in ("validation", "test"):
        contexts, gold = parts[split]
        predictions = []
        for context in contexts:
            found = extract_symptoms_with_context(context.replace("[sym]", "đau họng"))
            predictions.append(next((state for field, state in zip(expected_fields, names)
                                     if "sore_throat" in found[field]), "unknown"))
        results[split] = scores(gold, predictions, list(STATES))
    return results


def alias_parts():
    mapping = {}
    counts = Counter()
    for code, phrases in SYMPTOM_KEYWORDS_RAW.items():
        for phrase in {fold_text(p) for p in phrases}:
            counts[phrase] += 1
            mapping[phrase] = code
    rows = sorted((phrase, code) for phrase, code in mapping.items() if counts[phrase] == 1)
    groups = [re.sub(r"\b(?:rat|nhieu|nang|nhe|keo dai|du doi|lam)\b", "", phrase).strip() for phrase, _ in rows]
    training, remainder = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED).split(rows, groups=groups))
    valid_indices, test_indices = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=SEED).split(
        remainder, groups=np.asarray(groups)[remainder]))
    indices = {"train": training, "validation": remainder[valid_indices], "test": remainder[test_indices]}
    assert not set(groups[i] for i in indices["validation"]) & set(groups[i] for i in indices["test"])
    return {split: ([rows[i][0] for i in subset], [rows[i][1] for i in subset]) for split, subset in indices.items()}


def retrieval_study():
    entries, vectorizer, matrix = index()
    projector = TruncatedSVD(n_components=48, random_state=SEED).fit(matrix)
    representations = normalize(projector.transform(matrix))
    predictions = {}
    for row in read_cases()["cases"]:
        if row["facts"] or row.get("other") or NON_REPORT.search(fold_text(row["text"])):
            continue
        text = row["text"]
        lex = list(symptom_language_candidates(text))
        sparse = rank_candidates(text)
        query = normalize(projector.transform(vectorizer.transform([fold_text(text)])))[0]
        ranked = sorted(zip(entries, representations @ query), key=lambda item: -item[1])
        lsa = list(dict.fromkeys(code for (code, _), _ in ranked))
        direct = extract_symptoms_with_context(text)["confirmed"]
        predictions[row["id"]] = (row, sparse, {"rules": direct, "lexical": lex,
                                               "char_tfidf": [code for code, _ in sparse], "lsa_48": lsa})

    def accepted(scores, minimum, margin):
        if scores and scores[0][1] >= minimum and (len(scores) == 1 or scores[0][1] - scores[1][1] >= margin):
            return scores[0][0]
        return None

    development = [item for item in predictions.values() if item[0]["split"] == "development"]
    grid = [(threshold, gap) for threshold in (.45, .50, .55, .60, .65) for gap in (.05, .08, .12, .18)]
    trials = []
    for minimum, margin in grid:
        correct = sum(accepted(ranked, minimum, margin) == row.get("candidate") for row, ranked, _ in development)
        false_suggestions = sum(accepted(ranked, minimum, margin) is not None and
                                accepted(ranked, minimum, margin) != row.get("candidate") for row, ranked, _ in development)
        trials.append((correct, -false_suggestions, minimum, margin))
    _, _, minimum, margin = max(trials)
    result = {"selection_split": "development (engineering validation)", "minimum": minimum, "margin": margin}
    for split in ("development", "challenge"):
        subset = [item for item in predictions.values() if item[0]["split"] == split]
        positives = [item for item in subset if item[0].get("candidate")]
        result[split] = {mode: {"queries": len(positives),
                               "hits_at_1": sum(row["candidate"] in choices[mode][:1] for row, _, choices in positives),
                               "hits_at_3": sum(row["candidate"] in choices[mode][:3] for row, _, choices in positives)}
                         for mode in ("rules", "lexical", "char_tfidf", "lsa_48")}
        result[split]["gated"] = {"rows": len(subset), "correct": sum(
            accepted(ranked, minimum, margin) == row.get("candidate") for row, ranked, _ in subset),
            "suggestions": sum(accepted(ranked, minimum, margin) is not None for _, ranked, _ in subset)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    assertion = assertion_parts()
    aliases = alias_parts()
    lr = lambda: LogisticRegression(C=8, max_iter=600, random_state=SEED)
    variants = {"word-lr": ("word", lr()), "char-lr": ("char", lr()),
                "char-svm": ("char", LinearSVC(C=1, random_state=SEED))}
    with threadpool_limits(limits=2):
        source_results = fit_models(assertion, {**variants, "char-mlp": ("char", MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=500, random_state=SEED))}, list(STATES), args.output, "assertion")
        alias_results = fit_models(aliases, variants, sorted(SYMPTOM_KEYWORDS_RAW), args.output, "symptom")
        retrieval = retrieval_study()
    report = {"timestamp_utc": started, "seed": SEED, "device": f"{platform.system()} CPU",
              "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
              "inputs": {p.relative_to(ROOT).as_posix(): sha(p) for p in
                         [FIXTURE, ROOT / "data/assertion_patterns.jsonl", ROOT / "nlp.py", Path(__file__)]},
              "assertion_split": {k: len(x) for k, (x, _) in assertion.items()},
              "alias_split": {k: len(x) for k, (x, _) in aliases.items()},
              "assertion_models": {"dictionary_rules": rule_assertions(assertion), **source_results},
              "symptom_models": alias_results, "retrieval": retrieval}
    with (args.output / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"assertion_validation": {k: row["validation"]["macro_f1"] for k, row in source_results.items()},
                      "symptom_validation": {k: row["validation"]["macro_f1"] for k, row in alias_results.items()},
                      "retrieval": retrieval}, indent=2))


if __name__ == "__main__":
    main()
