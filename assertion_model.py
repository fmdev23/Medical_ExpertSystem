"""Small local assertion classifiers: known symptom context -> four states.

The vocabulary detects which symptom is mentioned. ML/MLP only predict whether
that mention is present, absent, resolved or unknown. They do not predict disease.
"""
import hashlib
import json
import re
import time
import warnings
from functools import lru_cache
from pathlib import Path

from nlp import extract_symptoms_with_context, fold_text

ROOT = Path(__file__).resolve().parent
STATES = ("absent", "present", "resolved", "unknown")
METHODS = ("dictionary", "ml", "mlp")
TASK = "symptom_assertion_state_v1"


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


def train_assertion(method, dataset=None):
    if method not in {"ml", "mlp"}:
        raise ValueError("Unsupported train method")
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
    output = ROOT / "artifacts" / f"assertion_{method}.joblib"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".joblib.tmp")
    joblib.dump({"model":model,"metadata":report}, temporary)
    temporary.replace(output)
    report["artifact_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    load_assertion.cache_clear()
    return report


@lru_cache(maxsize=2)
def load_assertion(method, version):
    import joblib
    artifact = joblib.load(ROOT/"artifacts"/f"assertion_{method}.joblib")
    if artifact["metadata"]["task"] != TASK:
        raise ValueError("Incompatible model task")
    return artifact


def analyse(text, method="dictionary", *, extraction=None):
    if method not in METHODS:
        raise ValueError("Unknown analysis method")
    base = extract_symptoms_with_context(text) if extraction is None else extraction
    fields = [("confirmed","present"),("denied","absent"),("resolved","resolved"),("unknown","unknown")]
    if method == "dictionary":
        return {"status":"ready","labels":{c:s for f,s in fields for c in base.get(f,[])},
                "extraction":base,"method":method,"scope":"deterministic_research_baseline"}
    path = ROOT/"artifacts"/f"assertion_{method}.joblib"
    if not path.is_file():
        return {"status":"not_trained","labels":{},"method":method,"reason":"Run python train.py"}
    try:
        artifact = load_assertion(method,path.stat().st_mtime_ns)
    except (ImportError,OSError,ValueError,KeyError,EOFError,AttributeError):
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
        path=ROOT/"artifacts"/f"assertion_{method}.joblib"
        if path.is_file():
            try:
                metadata=load_assertion(method,path.stat().st_mtime_ns)["metadata"]
                methods.append({"method":method,"model":metadata["model"],"test":metadata["test"],
                                "split_counts":metadata["split_counts"],"scope":metadata["scope"]})
            except (OSError,ValueError,KeyError,ImportError,EOFError,AttributeError):
                methods.append({"method":method,"status":"unavailable"})
    return {"methods":methods,"clinical_validation":False}
