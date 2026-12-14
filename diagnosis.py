"""Load the verified local DDXPlus bundle and apply the separately approved policy."""
import json
import math
import os
import pickle
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

from conversation import age_scope
from diagnosis_data import DDX_SOURCE, DEMO_LABELS, ROOT


TASK = "symptom_disease_plan_c_v1"
ARTIFACT = ROOT / "artifacts/ddxplus_best.joblib"
MODEL_MANIFEST = ROOT / "data/ddxplus_model_manifest.json"
DEMO_ANCHORS = {
    "Influenza": {"cough", "sore_throat", "runny_nose"},
    "Bronchitis": {"cough"},
    "Viral pharyngitis": {"sore_throat"},
    "GERD": {"acidity"},
}


def rank_scores(model, features):
    """Return class order and the gap between the leading two model scores."""
    import numpy as np

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)
    else:
        scores = model.decision_function(features)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
    order = np.argsort(-scores, axis=1, kind="stable")
    rows = np.arange(len(features))
    gaps = scores[rows, order[:, 0]] - scores[rows, order[:, 1]]
    return np.asarray(model.classes_)[order], gaps


def _metadata_digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=4)
def _read_model(path, _checkpoint_stamp, manifest_path, _manifest_stamp):
    try:
        manifest = json.loads(manifest_path.read_text("utf-8"))
        length = manifest["checkpoint_bytes"]
        policy = manifest["runtime_policy"]
        if (manifest["version"] != 1 or manifest["task"] != TASK or manifest["dataset"] != "ddxplus"
                or not isinstance(policy, dict) or type(length) is not int or not 0 < length <= 4_194_304):
            return None, "invalid_manifest"
    except (OSError, ValueError, KeyError, TypeError):
        return None, "invalid_manifest"
    try:
        with path.open("rb") as stream:
            blob = stream.read(length + 1)
    except OSError:
        return None, "checkpoint_unreadable"
    if len(blob) != length or sha256(blob).hexdigest() != manifest.get("checkpoint_sha256"):
        return None, "hash_mismatch"
    try:
        if any(version(package) != manifest["software"][package] for package in ("joblib", "numpy", "scikit-learn")):
            return None, "incompatible"
        import joblib

        bundle = joblib.load(BytesIO(blob))
        pipeline = bundle["pipeline"]
        if (any(bundle[key] != manifest[key] for key in ("task", "dataset", "model", "run_id"))
                or [type(step).__name__ for _, step in pipeline.steps] != manifest["pipeline"]
                or len(pipeline.classes_) != manifest["class_count"]
                or not isinstance(bundle["symptoms"], (list, tuple))
                or len(pipeline.steps[0][1].feature_names_) != manifest["feature_count"]
                or _metadata_digest(pipeline.steps[0][1].feature_names_) != manifest["feature_sha256"]
                or _metadata_digest(bundle["policy"]) != manifest["archived_policy_sha256"]):
            return None, "incompatible"
        for label, rule in policy.items():
            if label not in DEMO_LABELS or label not in pipeline.classes_ or not math.isfinite(rule["margin"]):
                return None, "invalid_manifest"
        verified = {**bundle, "policy": policy, "checkpoint_sha256": manifest["checkpoint_sha256"]}
        return verified, "ready" if policy else "research_only"
    except (OSError, ImportError, ValueError, KeyError, TypeError, EOFError, AttributeError,
            IndexError, pickle.UnpicklingError):
        return None, "incompatible"


def model_availability():
    if os.getenv("DIAGNOSIS_MODEL", "auto").strip().lower() == "disabled":
        return None, "disabled"
    override = os.getenv("DIAGNOSIS_CHECKPOINT")
    artifact = Path(override) if override else ARTIFACT
    try:
        checkpoint = artifact.stat()
    except FileNotFoundError:
        return None, "checkpoint_missing"
    except OSError:
        return None, "checkpoint_unreadable"
    try:
        manifest = MODEL_MANIFEST.stat()
    except OSError:
        return None, "manifest_unavailable"
    return _read_model(artifact, (checkpoint.st_mtime_ns, checkpoint.st_ctime_ns, checkpoint.st_size),
                       MODEL_MANIFEST, (manifest.st_mtime_ns, manifest.st_ctime_ns, manifest.st_size))


def local_model():
    return model_availability()[0]


def assess_with_model(conv):
    if age_scope(conv.get("profile", {})) != "adult":
        return None
    bundle, status = model_availability()
    if status != "ready":
        return None
    info = {"provider": "local_diagnosis_model", "dataset": "ddxplus",
            "model": bundle["model"], "status": "insufficient_evidence"}
    inference = {"results": [], "uncertain": True, "gap": 0.0, "diagnosis": info}
    symptoms = set(conv["confirmed_symptoms"]) & set(bundle["symptoms"])
    if len(symptoms) < 2:
        return inference
    features = {"symptom:" + symptom: 1 for symptom in symptoms}
    ranks, gaps = rank_scores(bundle["pipeline"], [features])
    label = str(ranks[0, 0])
    policy = bundle["policy"].get(label)
    if not policy or not DEMO_ANCHORS[label] & symptoms:
        info["status"] = "outside_supported_scope"
        return inference
    if float(gaps[0]) < policy["margin"]:
        info["status"] = "uncertain"
        return inference
    code, title = DEMO_LABELS[label]
    info["status"] = "shown"
    inference["uncertain"] = False
    inference["results"] = [{
        "disease": code, "name_vi": title, "confidence": None,
        "score_type": "research_model_rank", "review_status": "synthetic_benchmark",
        "supporting": sorted(symptoms), "missing_all": [],
        "sources": [{"name": "DDXPlus English v2", "url": DDX_SOURCE}],
    }]
    return inference
