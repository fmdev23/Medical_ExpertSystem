"""Offline similarity for clarification. A candidate is never a confirmed finding."""
from functools import lru_cache
import re

from nlp import SYMPTOM_KEYWORDS_RAW, fold_text


SEARCH_TERMS = {
    "sore_throat": ("cộm họng", "họng cồm cộm", "nuốt nước miếng rát", "nuốt đau"),
    "dizziness": ("lâng lâng", "chao đảo", "lảo đảo", "mất thăng bằng"),
    "fatigue": ("rệu rạo", "không còn sức", "cạn sức", "rã rời"),
}
NON_REPORT = re.compile(r"\b(?:neu|gia su|vi du|chang han|mai lo|muon hoi|hoi ve|trieu chung cua|"
                        r"doc thay chu|nghe nguoi ta noi)\b")


@lru_cache(maxsize=1)
def index():
    from sklearn.feature_extraction.text import TfidfVectorizer
    entries = [(code, fold_text(alias)) for code, aliases in SYMPTOM_KEYWORDS_RAW.items()
               for alias in (*aliases, *SEARCH_TERMS.get(code, ())) if len(alias) > 2]
    vocabulary = [alias for _, alias in entries]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    return entries, vectorizer, vectorizer.fit_transform(vocabulary)


def rank_candidates(text, known=()):
    query = fold_text(text)
    if NON_REPORT.search(query):
        return []
    if len(query.split()) < 2:
        return []
    entries, vectorizer, matrix = index()
    values = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    excluded = set(known)
    best = {}
    for (code, _), score in zip(entries, values):
        if code not in excluded and score > best.get(code, 0):
            best[code] = float(score)
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))[:8]


def candidate_annotation(text, code, method, evidence=None, score=None):
    start = text.lower().find(evidence.lower()) if evidence else -1
    span = (start, start + len(evidence)) if start >= 0 else (0, len(text))
    return {"code": code, "entity_type": "SYMPTOM", "span": span,
            "normalized_span": (len(fold_text(text[:span[0]])), len(fold_text(text[:span[1]]))),
            "evidence": text[slice(*span)], "method": method, "confidence": score,
            "state": "unknown", "experiencer": "self", "context": "clarification_only"}


def clarification_candidate(text, known=()):
    # These thresholds were selected on development in train_nlp_v2.
    ranked = rank_candidates(text, known)
    if not ranked:
        return None
    code, score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    if score < .65 or score - runner_up < .18:
        return None
    return candidate_annotation(text, code, "char_tfidf", score=score)
