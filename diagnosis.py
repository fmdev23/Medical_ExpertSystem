"""Use the locally trained DDXPlus pipeline in the Vietnamese chat."""
import logging
import os
from functools import lru_cache

from diagnosis_data import DDX_SOURCE, DEMO_LABELS, ROOT


TASK = "symptom_disease_plan_c_v1"
ARTIFACT = ROOT / "artifacts/ddxplus_best.joblib"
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


@lru_cache(maxsize=2)
def _read_model(path, modified):
    import joblib

    bundle = joblib.load(path)
    if bundle["task"] != TASK or bundle["dataset"] != "ddxplus":
        raise ValueError("Incompatible local disease model")
    if not set(bundle["policy"]).issubset(DEMO_LABELS):
        raise ValueError("Unknown disease display label")
    return bundle


def local_model():
    if os.getenv("DIAGNOSIS_MODEL", "auto").strip().lower() == "disabled":
        return None
    try:
        modified = ARTIFACT.stat().st_mtime_ns
        bundle = _read_model(ARTIFACT, modified)
        return bundle if bundle["policy"] else None
    except FileNotFoundError:
        return None
    except (OSError, ImportError, ValueError, KeyError, TypeError, EOFError, AttributeError) as exc:
        logging.getLogger(__name__).warning("Disease model unavailable: %s", type(exc).__name__)
        return None


def assess_with_model(conv):
    age = conv.get("profile", {}).get("age")
    if age is None or age < 18:
        return None
    bundle = local_model()
    if bundle is None:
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
