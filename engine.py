"""
file engine.py
=============================================================
  INFERENCE ENGINE
=============================================================
"""

from typing import List, Dict, Any, Optional
from knowledge_base import get_sources_for_rule

# ─── LOAD VÀ MERGE RULES ─────────────────────────────────

def _load_merged_rules() -> List[Dict]:
    """
    Load rule trực tiếp từ file rules_vie.py
    (File này đã được tối ưu, chuẩn hóa NLP và dịch 100% tiếng Việt)
    """
    try:
        from rules_vie import get_all_rules
        return get_all_rules()
    except ImportError:
        print("Lỗi: Không tìm thấy file rules_vie.py")
        return []

# Cache rules tại module load time
_RULES_CACHE: List[Dict] = []

def get_all_rules() -> List[Dict]:
    global _RULES_CACHE
    if not _RULES_CACHE:
        _RULES_CACHE = _load_merged_rules()
    return _RULES_CACHE


# ─── THRESHOLDS & PARAMS ──────────────────────────────────
# Ten common adult research groups; legacy inventory remains available as baseline.
DEMO_DISEASES = (
    "influenza", "common_cold", "pharyngitis", "bronchitis", "gastroenteritis",
    "food_poisoning", "gerd", "migraine", "allergy", "uti",
)

CONFIDENCE_THRESHOLD = 0.38
UNCERTAINTY_GAP      = 0.12
MAX_RESULTS          = 3
SYMPTOM_COUNT_BONUS  = 0.08
MAX_BONUS            = 0.15
INTENSITY_WEIGHT     = 0.06

SOFT_MATCH_THRESHOLD = 0.70   # ≥70% of if_all must be present
SOFT_MISS_PENALTY    = 0.08   # confidence reduction per missing if_all symptom


# ─── CORE MATCHING ────────────────────────────────────────

def _check_rule(
    rule:            Dict,
    symptoms:        List[str],
    denied_symptoms: List[str],
    intensities:     Dict[str, float],
    mention_counts:  Dict[str, int],
) -> Optional[Dict]:
    user_symptoms = set(symptoms)
    denied_set    = set(denied_symptoms)

    for symptom in rule.get("if_none", []):
        if symptom in user_symptoms:
            return None

    if_all = rule.get("if_all", [])
    for required in if_all:
        if required in denied_set:
            return None

    if not if_all:
        return None

    matched_all = [s for s in if_all if s in user_symptoms]
    missing_all  = [s for s in if_all if s not in user_symptoms]

    all_coverage = len(matched_all) / len(if_all)

    if all_coverage < SOFT_MATCH_THRESHOLD:
        return None

    if_any = rule.get("if_any", [])
    matched_any = [s for s in if_any if s in user_symptoms]

    if if_any and not matched_any:
        return None

    any_coverage  = (len(matched_any) / len(if_any)) if if_any else 0.0
    if len(if_all) <= 1:
        all_weight = 0.55
    elif len(if_all) == 2:
        all_weight = 0.70
    else:
        all_weight = 0.78
    match_score   = all_weight * all_coverage + (1 - all_weight) * any_coverage

    extra_any   = max(0, len(matched_any) - 1)
    count_bonus = min(extra_any * SYMPTOM_COUNT_BONUS, MAX_BONUS)
    mandatory_bonus = 0.06 if len(if_all) >= 2 and not missing_all else 0.0

    intensity_bonus = 0.0
    for s in matched_all:
        factor = intensities.get(s, 1.0)
        if factor > 1.0:
            intensity_bonus += (factor - 1.0) * INTENSITY_WEIGHT
    intensity_bonus = min(intensity_bonus, 0.08)

    mention_bonus = 0.0
    for s in matched_all + matched_any:
        count = mention_counts.get(s, 1)
        if count > 1:
            mention_bonus += 0.01 * min(count - 1, 3)
    mention_bonus = min(mention_bonus, 0.05)

    soft_penalty = len(missing_all) * SOFT_MISS_PENALTY

    base  = rule.get("confidence", 0.85)
    final = base * (0.45 + 0.55 * match_score)
    final += count_bonus + mandatory_bonus + intensity_bonus
    final -= soft_penalty
    final  = round(min(max(final, 0.0), 0.97), 3)

    if final < CONFIDENCE_THRESHOLD:
        return None

    supporting = list(dict.fromkeys(matched_all + matched_any))

    return {
        "rule_id":         rule["id"],
        "disease":         rule["disease"],
        "name_vi":         rule["name_vi"],
        "confidence":      final,
        "score_type":      "rule_match",
        "review_status":   "research_unvalidated",
        "explain":         rule.get("explain", ""),
        "advice":          rule.get("advice", ""),
        "severity":        rule.get("severity", "medium"),
        "see_doctor":      rule.get("see_doctor", True),
        "matched_all":     matched_all,
        "matched_any":     matched_any,
        "supporting":      supporting,
        "match_score":     round(match_score, 3),
        "count_bonus":     round(count_bonus, 3),
        "mandatory_bonus": round(mandatory_bonus, 3),
        "missing_all":     missing_all,
        "soft_penalty":    round(soft_penalty, 3),
        "sources":         get_sources_for_rule(rule["disease"]),
    }


def _apply_differential_penalty(results: List[Dict]) -> List[Dict]:
    if len(results) < 2:
        return results
    for i, r_a in enumerate(results):
        set_a = set(r_a["matched_all"] + r_a["matched_any"])
        for j, r_b in enumerate(results):
            if i == j:
                continue
            set_b = set(r_b["matched_all"] + r_b["matched_any"])
            if set_a.issubset(set_b) and len(set_b) > len(set_a):
                penalty = 0.04
                results[i] = {**r_a, "confidence": round(r_a["confidence"] - penalty, 3)}
                break
    return results


# ─── PUBLIC API ───────────────────────────────────────────

def run_inference(
    symptoms:        List[str],
    denied_symptoms: Optional[List[str]] = None,
    intensities:     Optional[Dict[str, float]] = None,
    mention_counts:  Optional[Dict[str, int]] = None,
    disease_scope: Optional[List[str]] = None,
    profile: Optional[Dict] = None,
) -> Dict[str, Any]:

    if not symptoms:
        return {"results": [], "uncertain": True, "gap": 0.0}

    denied   = denied_symptoms or []
    intens   = intensities or {}
    mentions = mention_counts or {}

    rules   = get_all_rules()
    if disease_scope is not None:
        allowed = set(disease_scope)
        rules = [r for r in rules if r["disease"] in allowed]
    matches = []

    for rule in rules:
        if profile is not None and rule["disease"]=="migraine":
            # Headache plus dizziness alone is too nonspecific. These are
            # conservative educational prerequisites, not diagnostic criteria.
            characteristic=profile.get("headache_side")=="một bên" or profile.get("headache_quality")=="theo nhịp mạch"
            associated=bool({"nausea","vomiting"}&set(symptoms)) or profile.get("sensory_sensitivity") is True
            if not (characteristic and associated):
                continue
        result = _check_rule(rule, symptoms, denied, intens, mentions)
        if result is not None:
            matches.append(result)

    matches = _apply_differential_penalty(matches)
    matches = [r for r in matches if r["confidence"] >= CONFIDENCE_THRESHOLD]
    matches.sort(key=lambda x: x["confidence"], reverse=True)
    top = matches[:MAX_RESULTS]

    uncertain = not top or top[0]["confidence"] < 0.68
    gap = 1.0
    if len(top) >= 2:
        gap       = round(top[0]["confidence"] - top[1]["confidence"], 3)
        uncertain = uncertain or gap < UNCERTAINTY_GAP

    return {
        "results":   top,
        "uncertain": uncertain,
        "gap":       gap,
    }
