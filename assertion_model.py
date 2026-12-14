"""Small local assertion classifiers: known symptom context -> four states.

The vocabulary detects which symptom is mentioned. ML/MLP only predict whether
that mention is present, absent, resolved or unknown. They do not predict disease.
"""
import hashlib
import json
import os
import pickle
import re
import time
import warnings
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from nlp import extract_symptoms_with_context, fold_text

ROOT = Path(__file__).resolve().parent
STATES = ("absent", "present", "resolved", "unknown")
METHODS = ("dictionary", "ml", "mlp")
TASK = "symptom_assertion_state_v1"
RELEASE_HASHES = {
    "ml": "0e26cecffa7ca3578cd2505777ce514c77954a6ac0ebf2722894a1d8a7b9fe2b",
    "mlp": "d24aade90d970384ed5ac2e976cbc32a426feb369601c332a5863c237066c0ef",
}


def context_key(text):
    return re.sub(r"\s+", " ", fold_text(text)).strip(" .!?")


def read_patterns(path):
    rows = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]
    groups, contexts, identifiers = {}, {}, set()
    for row in rows:
        if not {"id", "group_id", "context", "state", "split", "origin", "review_status"} <= row.keys():
            raise ValueError("Missing pattern metadata")
        if row["id"] in identifiers or row["state"] not in STATES or row["split"] not in {"train", "validation", "test"}:
            raise ValueError("Invalid or duplicated pattern")
        identifiers.add(row["id"])
        if row["context"].count("[SYM]") != 1:
            raise ValueError("Each context must mark exactly one target symptom")
        group, key = row["group_id"], context_key(row["context"])
        for index, value in [(groups, group), (contexts, key)]:
            if value in index and index[value] != row["split"]:
                raise ValueError("Pattern/group leakage across splits")
            index[value] = row["split"]
    for split in ("train", "validation", "test"):
        if {r["state"] for r in rows if r["split"] == split} != set(STATES):
            raise ValueError("Each split must contain every assertion class")
    return rows


def train_assertion(method, dataset=None, output_dir=None):
    if method not in {"ml", "mlp"}:
        raise ValueError("Unsupported train method")
    output = Path(output_dir or ROOT / "artifacts/assertion-research") / f"assertion_{method}.joblib"
    if output.exists():
        raise FileExistsError("Choose a new output directory to preserve the existing assertion model")
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    dataset = Path(dataset or ROOT / "data/assertion_patterns.jsonl")
    rows = read_patterns(dataset)
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    steps = [("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))]
    if method == "ml":
        steps.append(("classifier", LogisticRegression(C=8, max_iter=600, random_state=42)))
    else:
        steps += [("svd", TruncatedSVD(n_components=32, random_state=42)),
                  ("scale", StandardScaler()),
                  ("classifier", MLPClassifier(hidden_layer_sizes=(32,16), activation="relu", solver="adam",
                                                max_iter=500, random_state=42, batch_size=16, tol=1e-4))]
    model = Pipeline(steps)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit([context_key(r["context"]) for r in parts["train"]], [r["state"] for r in parts["train"]])
    probabilities = model.predict_proba([context_key(r["context"]) for r in parts["validation"]])
    classes = model.classes_.tolist()
    truth = [r["state"] for r in parts["validation"]]
    def decisions(prob, threshold):
        return [classes[p.argmax()] if p.max() >= threshold else "unknown" for p in prob]
    threshold = max([0., .4, .5, .6, .7], key=lambda t: f1_score(truth, decisions(probabilities,t), labels=list(STATES), average="macro", zero_division=0))
    test_prob = model.predict_proba([context_key(r["context"]) for r in parts["test"]])
    expected = [r["state"] for r in parts["test"]]
    predicted = decisions(test_prob, threshold)
    report = {"task": TASK, "method": method, "model": "tfidf_logistic_regression" if method == "ml" else "tfidf_svd_mlp_32_16",
              "scope": "authored_synthetic_language_patterns", "clinical_validation": False,
              "independent_human_review": False, "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
              "split_counts": {s:len(v) for s,v in parts.items()}, "classes": classes, "confidence_threshold": threshold,
              "validation_macro_f1": float(f1_score(truth,decisions(probabilities,threshold),labels=list(STATES),average="macro",zero_division=0)),
              "test": {"accuracy":float(accuracy_score(expected,predicted)), "macro_f1":float(f1_score(expected,predicted,labels=list(STATES),average="macro",zero_division=0)),
                       "confusion_matrix":confusion_matrix(expected,predicted,labels=list(STATES)).tolist(),"class_order":list(STATES)},
              "training_seconds":time.perf_counter()-started,"warnings":[str(w.message) for w in caught],
              "errors":[dict(context=r["context"],expected=r["state"],predicted=p) for r,p in zip(parts["test"],predicted) if r["state"]!=p]}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".joblib.tmp")
    joblib.dump({"model":model,"metadata":report}, temporary)
    temporary.replace(output)
    report["artifact_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    report["artifact_path"] = str(output)
    _read_assertion.cache_clear()
    return report


def assertion_artifact(method):
    directory = os.getenv("YAI_ASSERTION_RESEARCH_DIR")
    if directory:
        return Path(directory) / f"assertion_{method}.joblib", os.getenv(f"YAI_ASSERTION_{method.upper()}_SHA256", "")
    return ROOT / "artifacts" / f"assertion_{method}.joblib", RELEASE_HASHES[method]


@lru_cache(maxsize=4)
def _read_assertion(path, expected, _signature):
    with path.open("rb") as stream:
        data = stream.read(4_194_305)
    if len(data) > 4_194_304 or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unverified assertion checkpoint")
    import joblib

    artifact = joblib.load(BytesIO(data))
    if artifact["metadata"]["task"] != TASK:
        raise ValueError("Incompatible model task")
    return artifact


def load_assertion(method):
    path, expected = assertion_artifact(method)
    info = path.stat()
    return _read_assertion(path, expected, (info.st_mtime_ns, info.st_ctime_ns, info.st_size))


def analyse(text, method="dictionary", *, extraction=None):
    if method not in METHODS:
        raise ValueError("Unknown analysis method")
    base = extract_symptoms_with_context(text) if extraction is None else extraction
    fields = [("confirmed","present"),("denied","absent"),("resolved","resolved"),("unknown","unknown")]
    if method == "dictionary":
        return {"status":"ready","labels":{c:s for f,s in fields for c in base.get(f,[])},
                "extraction":base,"method":method,"scope":"deterministic_research_baseline"}
    path, _ = assertion_artifact(method)
    if not path.is_file():
        return {"status":"not_trained","labels":{},"method":method,"reason":"Run python train.py"}
    try:
        artifact = load_assertion(method)
    except (ImportError, OSError, ValueError, KeyError, EOFError, AttributeError, pickle.UnpicklingError):
        return {"status":"unavailable","labels":{},"method":method,"reason":"local_model_unavailable"}
    mentions = base.get("mentions",[])
    result = {"confirmed":[],"denied":[],"resolved":[],"unknown":[],"intensities":{},"mentions":[]}
    if base.get("needs_subject_confirmation"):
        result = base
    elif mentions:
        model = artifact["model"]
        probabilities = model.predict_proba([context_key(m["context"]) for m in mentions])
        threshold = artifact["metadata"]["confidence_threshold"]
        field_by_state = {state:field for field,state in fields}
        for mention,p in zip(mentions,probabilities):
            state = str(model.classes_[p.argmax()]) if p.max() >= threshold else "unknown"
            # Explicit uncertainty and intrinsic negative-worded complaints keep the
            # extraction contract. Learned labels never create a new symptom.
            if mention["state"] == "unknown":
                state = "unknown"
            item = {**mention,"state":state,"state_confidence":round(float(p.max()),4)}
            result[field_by_state[state]].append(item["code"])
            result["mentions"].append(item)
            if state == "present":
                result["intensities"][item["code"]] = item["intensity"]
    labels = {c:s for field,s in fields for c in result.get(field,[])}
    return {"status":"ready","method":method,"labels":labels,"extraction":result,
            "model":artifact["metadata"]["model"],"scope":artifact["metadata"]["scope"],"clinical_validation":False}


def experiment_summary():
    methods=[]
    for method in ("ml","mlp"):
        path, _ = assertion_artifact(method)
        if path.is_file():
            try:
                metadata=load_assertion(method)["metadata"]
                methods.append({"method":method,"model":metadata["model"],"test":metadata["test"],
                                "split_counts":metadata["split_counts"],"scope":metadata["scope"]})
            except (OSError, ValueError, KeyError, ImportError, EOFError, AttributeError, pickle.UnpicklingError):
                methods.append({"method":method,"status":"unavailable"})
    return {"methods":methods,"clinical_validation":False}
