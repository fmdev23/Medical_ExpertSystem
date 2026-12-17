"""Evidence for the current turn and non-clinical conversation context."""

import re

from nlp import SYMPTOM_DISPLAY, before_unverified_cause, factual_text
from nlp_text import SHORT_NEGATION, TextView, dialect_view, search_view


AFFECT_LABELS = {
    "sadness": "đang buồn hoặc rầu", "worry": "đang lo", "anxiety": "cảm thấy bất an", "fear": "đang thấy sợ",
    "frustration": "đang bực bội", "stress": "đang căng thẳng", "low_motivation": "chẳng có hứng làm gì",
    "loneliness": "đang thấy cô đơn", "distress": "đang thấy bế tắc",
}
_AFFECT_CUES = {
    "sadness": r"rau|buon(?!\s+(?:non|oi|ngu|tieu|di ngoai|di cau|cuoi)\b)|chan nan|nang long",
    "worry": r"lo lang|(?:hoi|rat|dang|van) lo|lo(?= (?:khong|chua) biet)|lo (?:qua|lam|vi|cho)\b",
    "anxiety": r"bat an|thap thom|lo au|trong (?:long|da)(?: (?:toi|tui|minh|em))? bon chon(?: khong yen)?",
    "fear": r"(?:hoi|rat|dang|thay) so\b(?! (?:do|lieu|lan|tien|luong|dien)\b)|so (?:qua|lam|hai)\b|"
            r"so(?= (?:(?:minh|toi|tui|em) )?(?:se|sap|lai|co the)\b)",
    "frustration": r"buc (?:minh|boi|qua|lam)|that vong",
    "stress": r"cang thang|ap luc|stress",
    "low_motivation": r"(?:chang|khong) (?:muon lam gi|co tinh than|co hung lam gi)",
    "loneliness": r"co don|lac long",
    "distress": r"be tac|tuyet vong|khong con (?:hy vong|loi thoat)",
}
_AFFECT_PATTERNS = {kind: re.compile(r"\b(?:" + terms + r")\b") for kind, terms in _AFFECT_CUES.items()}
_AFFECT_PARAPHRASES = {
    "anxiety": re.compile(r"\btrong (?:long|da)(?: (?:toi|tui|minh|em|cu|thay|cam thay)){0,4} (?:khong|chang) yen\b"),
    "sadness": re.compile(r"\b(?:trong )?long(?: (?:toi|tui|minh|em|thay|cu)){0,4} nang triu\b"),
}
_CLAUSE_BOUNDARY = re.compile(r"[,.!?;]|\b(?:nhung|ma|va)\b|(?<!khong )(?<!chang )(?<!chua )\bcon\b")
_EFFECT_SCOPE = re.compile(r"\b(?:khong|chang|chua)(?: (?:he|con|thay|cam thay|rat|hoi|dang))*\s*$")
_ENDED_SCOPE = re.compile(r"\b(?:da )?(?:het|khoi|khong con)(?: (?:thay|cam thay|rat|hoi))*\s*$")
_STILL_SCOPE = re.compile(r"\b(?:khong|chua) (?:he )?(?:het|khoi)\s*$")
_PAST_SCOPE = re.compile(r"\b(?:hoi truoc|truoc day|da tung|hom qua)\b")
_CURRENT_SCOPE = re.compile(r"\b(?:gio|hien tai|hom nay|nay|van|dang)\b")
_UNCERTAIN_COMPLAINT = re.compile(
    r"\b(?:(?:trong )?nguoi (?:cu |thay )?(?:lu du|ban than|luoi luoi|ky ky|la la)|"
    r"dau (?:tui |toi |minh )?(?:cu )?ong ong)\b"
)
_MODIFIER = re.compile(r"\b(?P<cue>nang hon|tang len|dau hon|do(?: hon)?|giam|bot) (?:khi|luc) (?P<condition>[^,.;!?]{1,56})")
_SPACES = " .,!?:;…"
AFFECT_FRESH_TURNS = 4


def affect_observations(text, proposed=()):
    """Combine local self-reports and cloud evidence with local polarity and time."""
    actual = factual_text(text)
    view = search_view(dialect_view(TextView.from_text(actual))).sub(SHORT_NEGATION, "khong")
    proposed_by_kind = {}
    for row in proposed:
        evidence = row["evidence"]
        if actual.count(evidence) == 1:
            start = actual.index(evidence)
            proposed_by_kind.setdefault(row["kind"], []).append((start, start + len(evidence)))
    observations = []
    for kind, pattern in (*_AFFECT_PATTERNS.items(), *(
            (kind, _AFFECT_PARAPHRASES[kind]) for kind in proposed_by_kind if kind in _AFFECT_PARAPHRASES)):
        paraphrase = pattern is _AFFECT_PARAPHRASES.get(kind)
        for match in pattern.finditer(view.text):
            if re.match(r"[^,.!;?]*\?", view.text[match.end():]):
                continue
            start, end = view.span(*match.span())
            left = _CLAUSE_BOUNDARY.split(view.text[:match.start()])[-1]
            right = _CLAUSE_BOUNDARY.split(view.text[match.end():], maxsplit=1)[0]
            temporal = "past" if _PAST_SCOPE.search(left) and not _CURRENT_SCOPE.search(left) else "current"
            ended = _ENDED_SCOPE.search(left) if not _STILL_SCOPE.search(left) else None
            denied = _EFFECT_SCOPE.search(left) or ended
            agrees = any(a <= start < end <= b for a, b in proposed_by_kind.get(kind, ()))
            if paraphrase and not agrees:
                continue
            evidence = actual[start:end]
            if (kind == "fear" and re.search(r"\bsố\b", evidence.lower())) or (
                    kind == "sadness" and (evidence.casefold() == "buôn" or (
                        evidence.casefold() == "rau" and not re.match(r" (?:qua|lam|ghe|chet|thui|thoi)\b", view.text[match.end():])
                        and not re.search(r"\b(?:thay (?:rat|hoi)|dang|rat|hoi) $", left)))):
                continue
            if denied:
                scope = view.span(match.start() - len(left) + denied.start(), match.end())
                evidence = actual[slice(*scope)]
            state = "resolved" if ended else "absent" if denied else "present"
            intensity = ("high" if re.search(r"\b(?:rat|vo cung|cuc ky)$", left.strip()) or re.match(r"\s*(?:qua|lam|ghe)\b", right)
                         else "low" if re.search(r"\bhoi$", left.strip()) else None)
            observations.append((start, {"kind": kind, "state": state,
                                         "evidence": evidence, "temporal": temporal, "confidence": "explicit",
                                         "source": "groq" if paraphrase else "local+groq" if agrees else "local",
                                         "validation": "grounded", **({"intensity": intensity} if intensity else {})}))
    latest = {}
    for _, item in sorted(observations, key=lambda row: row[0]):
        latest[item["kind"], item["temporal"]] = item
    return list(latest.values())


def separate_affect_mentions(understood, affect):
    """Keep an affect mention out of clinical facts when both refer to the same phrase."""
    evidence = [fold_key for item in affect if (fold_key := search_view(TextView.from_text(item["evidence"])).text)]

    def affect_only(mention):
        surface = mention.get("match_text", "")
        return (mention["code"] == "anxiety" or surface == "bon chon khong yen") and any(
            surface and (surface in quote or quote in surface) for quote in evidence)

    clinical = [mention for mention in understood.get("all_mentions", ()) if not affect_only(mention)]
    for index in reversed(range(len(understood.get("mentions", ())))):
        mention = understood["mentions"][index]
        if not affect_only(mention):
            continue
        code = mention["code"]
        for field in ("confirmed", "denied", "resolved", "unknown"):
            if code in understood.get(field, ()):
                understood[field].remove(code)
        understood["intensities"].pop(code, None)
        replacement = next((m for m in reversed(clinical) if m["code"] == code), None)
        if replacement:
            understood["mentions"][index] = replacement
            field = {"present": "confirmed", "absent": "denied"}.get(replacement["state"], replacement["state"])
            understood.setdefault(field, []).append(code)
            if field == "confirmed":
                understood["intensities"][code] = replacement["intensity"]
        else:
            understood["mentions"].pop(index)
    if "all_mentions" in understood:
        understood["all_mentions"] = clinical


def uncertain_complaints(text, proposal=None):
    actual = factual_text(text)
    if not actual.strip(_SPACES) or actual.rstrip().endswith("?"):
        return []
    view = search_view(dialect_view(TextView.from_text(actual))).sub(SHORT_NEGATION, "khong")
    candidates = {}
    for match in _UNCERTAIN_COMPLAINT.finditer(view.text):
        if not _EFFECT_SCOPE.search(_CLAUSE_BOUNDARY.split(view.text[:match.start()])[-1]):
            evidence = actual[slice(*view.span(*match.span()))]
            candidates[evidence] = "local"
    if proposal and proposal["subject"] == "self" and proposal["intent"] in {"medical_symptom", "unknown"} and actual == text:
        for excerpt in proposal.get("unmapped", []):
            if text.count(excerpt) == 1 and not affect_observations(excerpt):
                candidates.setdefault(excerpt, "semantic")
    return [{"evidence": evidence, "source": source, "confidence": "needs_clarification"}
            for evidence, source in list(candidates.items())[:3]]


def reported_trigger(text):
    actual = factual_text(text)
    report = before_unverified_cause(actual)
    if report != actual:
        return actual[len(report):].strip(_SPACES)
    return None


def acknowledge_affect(conv, affect, observations, *, style=None):
    """Only an approved non-clinical phrase can be influenced by the provider."""
    previous = conv.get("affect_ack") or {}
    kinds = tuple(sorted(item["kind"] for item in affect))
    active = {item["kind"] for item in conv.get("affect_context", [])
              if conv["turn_count"] - item["turn"] <= AFFECT_FRESH_TURNS}
    if not kinds or set(kinds) <= (set(previous.get("kinds", ())) & active):
        return "", False
    accepted = {item["kind"]: item["evidence"] for item in affect}
    labels = [AFFECT_LABELS[kind] for kind in accepted][:2]
    conv["affect_ack"] = {"kinds": list(kinds), "turn": conv["turn_count"]}
    if style == "reflect" and observations:
        return "Mình nghe là bạn " + " và ".join(labels) + " trong lúc cơ thể cũng khó chịu.", True
    if style == "brief":
        return "Nghe bạn kể, mình hiểu là bạn " + " và ".join(labels) + ".", True
    return "Nghe bạn kể, mình hiểu bạn " + " và ".join(labels) + ".", False


def _mention_evidence(text, mention):
    for key in ("clause_span", "span"):
        if span := mention.get(key):
            excerpt = text[slice(*span)].strip(_SPACES)
            if excerpt:
                return excerpt
    return ""


def _reported_modifiers(evidence):
    view = search_view(dialect_view(TextView.from_text(evidence))).sub(SHORT_NEGATION, "khong")
    modifiers = []
    for match in _MODIFIER.finditer(view.text):
        if _EFFECT_SCOPE.search(view.text[:match.start()]):
            continue
        cue = match["cue"]
        modifiers.append({"direction": "aggravating" if cue in {"nang hon", "tang len", "dau hon"} else "relieving",
                          "condition": evidence[slice(*view.span(*match.span("condition")))].strip(),
                          "evidence": evidence[slice(*view.span(*match.span()))], "confidence": "explicit"})
    return modifiers


def record_turn_semantics(conv, prior, text, *, primary, understood, affect, unmapped, answer=None, information=False,
                          cloud_labels=(), candidates=()):
    """Persist emotion separately and journal only actual state transitions in facts."""
    turn = conv["turn_count"]
    evidence_by_code = {}
    source_by_code = {}
    mentions = []
    understood = understood or {}
    for mention in understood.get("mentions", ()):
        code = mention["code"]
        evidence = _mention_evidence(text, mention)
        if not evidence or code not in conv["facts"]:
            continue
        evidence_by_code[code] = mention.get("source_evidence", evidence)
        source_by_code[code] = "groq" if mention.get("method") == "semantic_reconciled" else "local_nlp"
        details = {name: item[0] for name, item in understood.get("fact_slot_values", {}).get(code, {}).items()}
        surface = text[slice(*mention["span"])] if mention.get("span") else evidence
        modifiers = _reported_modifiers(evidence) if mention["state"] == "present" and mention.get("temporal") == "current" else []
        mentions.append({"code": code, "label": SYMPTOM_DISPLAY[code], "evidence": evidence, "subject": "self",
                         "state": mention["state"], "temporal": mention.get("temporal", "current"),
                         "surface": surface, "details": details, "modifiers": modifiers,
                         "confidence": "uncertain" if mention["state"] == "unknown" and mention.get("temporal") != "past" else "explicit",
                         "source": source_by_code[code], "validation": "grounded"})
    historical = [{"code": item["code"], "turn": turn, "subject": "self", "evidence": evidence,
                   "source": "groq" if item.get("method") == "semantic_reconciled" else "local_nlp"}
                  for item in understood.get("all_mentions", understood.get("mentions", ()))
                  if item.get("temporal") == "past" and (evidence := _mention_evidence(text, item))]
    if historical:
        conv["historical_mentions"] = (conv.get("historical_mentions", []) + historical)[-32:]
    facts = conv["facts"]
    updated = [{"code": code, "from": prior.get(code), "to": row["state"], "turn": turn,
                "evidence": evidence_by_code.get(code) or (answer or {}).get("evidence") or text,
                "source": source_by_code.get(code, (answer or {}).get("source", "rules"))}
               for code, row in facts.items() if row["state"] != prior.get(code)]
    if updated:
        # Keep twelve changes per code. Existing sessions are read without backfilled evidence.
        entries = conv.get("fact_transitions", []) + updated
        by_code = {}
        for item in entries:
            by_code.setdefault(item["code"], []).append(item)
        conv["fact_transitions"] = sorted((item for items in by_code.values() for item in items[-12:]), key=lambda row: row["turn"])
    current = [item for item in affect if item["state"] == "present" and item["temporal"] == "current"]
    previous_affect = {item["kind"]: item for item in conv.get("affect_context", [])}
    context = {kind: item for kind, item in previous_affect.items() if turn - item["turn"] <= AFFECT_FRESH_TURNS}
    events = [{"kind": kind, "change": "expired", "turn": turn} for kind in previous_affect.keys() - context.keys()]
    current_observations = [item for item in affect if item["temporal"] == "current"]
    for item in current_observations:
        kind, state = item["kind"], item["state"]
        previous = context.get(kind)
        if state == "present":
            change = "continued" if previous else "new"
            if previous and item.get("intensity") and previous.get("intensity") != item["intensity"]:
                change = "intensity_changed"
            context[kind] = {**item, "turn": turn}
        else:
            change = state
            context.pop(kind, None)
        events.append({**item, "change": change, "turn": turn})
    if events or previous_affect:
        conv["affect_context"] = list(context.values())
    if events:
        conv["affect_events"] = (conv.get("affect_events", []) + events)[-32:]
    if unmapped:
        previous = conv.get("unmapped_candidate") or {}
        history = {item["evidence"]: item for item in previous.get("items", [])}
        history.update({item["evidence"]: {**item, "turn": turn} for item in unmapped})
        conv["unmapped_candidate"] = {"evidence": unmapped[0]["evidence"], "turn": turn,
                                      "state": "candidate", "items": list(history.values())[-8:]}
    intents = list(dict.fromkeys((primary, *(["medical_symptom"] if updated else []),
                                  *(["emotional_support"] if current else []),
                                  *(["clarification"] if answer else []), *(["health_information"] if information else []))))
    return {"intents": intents, "mentions": mentions, "affect": current, "affect_observations": affect,
            "unmapped": unmapped, "answer": answer, "transitions": updated,
            "verified_cloud_intents": [label for label in cloud_labels if label in intents],
            "clarification_candidates": list(candidates), "affect_changes": events, "historical_mentions": historical,
            "reported_possible_trigger": reported_trigger(text) if primary == "medical_symptom" else None}
