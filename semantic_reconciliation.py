"""Reconcile literal semantic suggestions with the local assertion parser."""

import re

from nlp import (SYMPTOM_DISPLAY, before_unverified_cause, extract_symptoms_with_context, factual_text,
                 fold_assertions, symptom_language_candidates)


# These constructions express an observed difficulty. General sensations and
# inferred consequences still need confirmation, even with an exact quote.
_DIRECT_REPORTS = {
    "restlessness": re.compile(r"\b(?:(?:khong|chang) (?:the )?(?:vao (?:duoc )?giac|chop mat)|"
                               r"chop mat (?:khong|chang) (?:noi|duoc))\b"),
    "loss_of_appetite": re.compile(r"\b(?:khong|chang) (?:con )?thiet an(?: uong)?\b"),
}
_CLARIFY_REPORTS = {
    "sore_throat": re.compile(r"\byet hau\b[^,;.!?]{0,40}\b(?:kho|rat|nham|vuong|com)\b"),
}
_BOUNDARY = re.compile(r"[;!?]|(?<!\d)\.|\.(?!\d)")
_QUALIFIED = {"present": "confirmed", "absent": "denied", "unknown": "unknown", "resolved": "resolved"}
_AMBIGUOUS_SCOPE = re.compile(r"\b(?:khong|chua|het|chang|nghi|neu|co the|hinh nhu)\b")


def _scope(text, start, end):
    left = 0
    for delimiter in _BOUNDARY.finditer(text):
        if delimiter.start() < start:
            left = delimiter.end()
        else:
            return left, delimiter.end(), delimiter[0] == "?" or delimiter.end() < end
    return left, len(text), False


def _same_state(item, proposal):
    if item["temporal"] == "past":
        return item["state"] == "unknown" and proposal["state"] == "historical"
    return (proposal["state"] == item["state"]
            or proposal["state"] == "recurrent" and item["state"] == "present"
            and re.search(r"\b(?:lai|tro lai|tai phat)\b", fold_assertions(proposal["evidence"])))


def _overlaps(left, right):
    return bool(left and right and left[0] < right[1] and right[0] < left[1])


def reconcile_symptom_proposals(text, understood, proposal, known, *, excluded_terms=()):
    """Add proven paraphrases, preserve explicit local facts, and keep weaker candidates separate."""
    local = {m["code"]: m for m in understood.get("mentions", ())}
    already = {code for field in _QUALIFIED.values() for code in understood.get(field, ())}
    factual = factual_text(text)
    decisions, candidates, direct = [], [], {}
    for item in proposal.get("facts", ()):
        code, evidence = item["code"], item["evidence"]
        if item["subject"] != "self" or code not in SYMPTOM_DISPLAY or text.count(evidence) != 1:
            decisions.append({"code": code, "status": "outside_self_view"})
            continue
        start = text.index(evidence)
        end = start + len(evidence)
        left, right, blocked = _scope(text, start, end)
        scope = text[left:right]
        spans_bound = evidence in factual and evidence in before_unverified_cause(scope) and not blocked
        if code in already:
            matched = local.get(code)
            agrees = spans_bound and matched and _overlaps((start, end), matched.get("span")) and _same_state(matched, item)
            decisions.append({"code": code, "status": "corroborated" if agrees else "local_precedence",
                              "evidence": evidence})
        elif spans_bound and (rule := _DIRECT_REPORTS.get(code)) and rule.search(fold_assertions(evidence)):
            direct[code] = (item, (start, end), (left, right), rule)
        elif (spans_bound and code not in known and item["state"] in {"present", "unknown"}
              and not _AMBIGUOUS_SCOPE.search(fold_assertions(scope)) and len(evidence.split()) >= 2
              and (code in symptom_language_candidates(evidence)
                   or (lexical := _CLARIFY_REPORTS.get(code)) and lexical.search(fold_assertions(evidence)))):
            candidates.append({"code": code, "evidence": evidence, "source": "groq", "status": "needs_confirmation"})
            decisions.append({"code": code, "status": "needs_confirmation", "evidence": evidence})
        else:
            decisions.append({"code": code, "status": "unverified", "evidence": evidence})

    resolved = []
    if direct:
        checked = extract_symptoms_with_context(text, excluded_terms=excluded_terms, contextual_cues=tuple(
            (code, span, rule) for code, (_, span, _, rule) in direct.items()))
        checked_mentions = {m["code"]: m for m in checked["mentions"]}
        for code, (item, span, scope, _) in direct.items():
            mention = checked_mentions.get(code)
            if not mention or not _overlaps(span, mention.get("span")) or not _same_state(mention, item):
                decisions.append({"code": code, "status": "assertion_unverified", "evidence": item["evidence"]})
                continue
            # A time preamble can belong to an adjacent clause in this sentence.
            # Widen only when no other recognized symptom shares the sentence.
            other_mention = any(m["code"] != code and _overlaps(scope, m.get("span")) for m in checked["all_mentions"])
            if not other_mention and factual_text(text[slice(*scope)]) == text[slice(*scope)]:
                mention["clause_span"] = scope
            mention.update(method="semantic_reconciled", source_evidence=item["evidence"], validation="grounded")
            understood.setdefault(_QUALIFIED[mention["state"]], []).append(code)
            if mention["state"] == "present":
                understood["intensities"][code] = mention["intensity"]
            understood.setdefault("mentions", []).append(mention)
            understood.setdefault("all_mentions", []).append(mention)
            resolved.append(code)
            decisions.append({"code": code, "status": "applied", "evidence": item["evidence"]})
    return resolved, candidates, decisions
