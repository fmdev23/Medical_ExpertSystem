"""Render a verified reply plan without giving a provider control of clinical text."""

from dataclasses import dataclass

from turn_semantics import AFFECT_LABELS


@dataclass(frozen=True)
class ResponsePlan:
    body: str
    default_opening: str
    openings: tuple[str, ...]


def plan_response(body, opening, emotions, *, physical):
    """Compile alternatives that express only the affect selected by the backend."""
    if not opening:
        return ResponsePlan(body, "", ())
    labels = " và ".join(AFFECT_LABELS[kind] for kind in emotions[:2])
    options = [opening, f"Nghe bạn kể, mình hiểu bạn {labels}.", f"Mình nghe bạn nói bạn {labels}."]
    if physical:
        options.append(f"Mình nghe là bạn {labels} trong lúc cơ thể cũng khó chịu.")
    return ResponsePlan(body, opening, tuple(dict.fromkeys(options)))


def render_response(plan, proposed_opening=None):
    """The clinical text, warnings and question are immutable."""
    accepted = proposed_opening is not None and proposed_opening in plan.openings
    opening = proposed_opening if accepted else plan.default_opening
    return " ".join(filter(None, (opening, plan.body))), accepted
