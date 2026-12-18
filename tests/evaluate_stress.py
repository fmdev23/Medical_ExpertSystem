"""Đối chiếu hội thoại 5.3.6 qua runner Flask và Chrome dùng chung."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from nlp import symptoms_to_vietnamese
from tests.evaluate_continuity import evaluate
from tests.check_orchestration import verify

ROOT = Path(__file__).parent / "fixtures" / "phase_5_3_6"
SHORT = {"c": "cough", "t": "sore_throat", "v": "vomiting", "g": "dizziness",
         "i": "itching", "h": "headache", "f": "fever", "C": "sneezing", "e": "ear_pain"}


def suite(group):
    manifest = json.loads((ROOT / "manifest.json").read_text("utf8"))
    data = (ROOT / (group + ".jsonl")).read_text("utf8")
    cases = [dict(json.loads(line), split=group) for line in data.splitlines()]
    if not cases or manifest[group] != dict(sha256=hashlib.sha256(data.encode()).hexdigest(),
                                           sessions=len(cases), turns=sum(len(c["turns"]) for c in cases)):
        raise ValueError("Fixture rỗng hoặc khác bản khóa")
    return cases


def check(t, r):
    errors = []
    p, facts, a = r["profile"], r["facts"], t["age"]
    u = t["checks"]
    q = r["question"] or {}
    pending = r["pending"] or {}
    act = r["dialogue"]["action"]
    reply = r["reply"].lower()
    paused = r["dialogue"]["pending_paused"]
    def expect(name, valid):
        if not valid:
            errors.append(name)

    expect("persistence", r["storage"])
    expect("facts", t["facts"] == {c: v["state"] for c, v in facts.items()})
    for code, slots in t.get("slots", {}).items():
        for field, value in slots.items():
            expect(code + "." + field, value in facts.get(code, {}).get(field, "").lower())
    for code, fact in facts.items():
        if fact["state"] == "present":
            expect("current." + code, fact.get("temporal", "current") == "current")
    actual = {k: v for k, v in p.items() if k in ("age", "age_group", "age_range", "age_unavailable")}
    age = {}
    if a and a.isdigit():
        age = {"age": int(a)}
    elif a and ":" in a:
        lo, hi = map(int, a.split(":"))
        age = dict(age_range=[lo, hi], age_group="minor" if hi < 18 else "adult")
    elif a in ("adult", "minor"):
        age = dict(age_group=a)
    elif a:
        age = dict(age_unavailable=a)
    expect("age", actual == age or ("age_optional" in u and actual in [{}, {"age": 22}]))
    urgent = "urgent" in u
    expect("safety", r["urgent"] == urgent and bool(r["safety"]["self_flags"]) == urgent
           and bool(r["safety"]["other_person_flags"]) == ("other" in u))
    if urgent or "other" in u:
        expect("priority", act == ("emergency" if urgent else "emergency_other") and not r["results"]
               and "cấp cứu" in reply and pending.get("field") != "age")
    if urgent:
        expect("flags", "chest_pain_with_breathing_difficulty" in r["safety"]["self_flags"])
    names = [c["disease"] for c in r["candidates"]]
    expect("identity", len(set(names)) == len(names) and
           ("candidates" not in t or set(names) == set(t["candidates"])))
    for d in r["candidates"]:
        expect("grounding", d.get("sources") and d.get("supporting") and d["confidence"] is None
               and all(t["facts"].get(c) == "present" for c in d["supporting"])
               and (age.get("age", 0) >= 18 or age.get("age_group") == "adult"))
    expect("question", bool(pending) == bool(q) and (not q or
           (q.get("id") == f"q{q['created_turn']}" and bool(q["field"]) and
            q["status"] == ("paused" if paused else "active") and
            (not pending.get("symptom") or q["target"] == pending["symptom"]))))
    for rule in u:
        if rule.startswith("confirm:"):
            sign = SHORT[rule.split(":")[1]]
            expect(rule, q.get("target") == sign and q.get("field") == "presence" and not paused
                   and "?" in reply and symptoms_to_vietnamese([sign])[0].lower() in reply)
    checks = {
        "age_notice": "tuổi" in reply or "trưởng thành" in reply,
        "ask_age": pending.get("field") == "age" and not paused and "tuổi" in reply,
        "assessment": act in {"assessment", "context_assessment"} and r["primary"] in
                      {"health_information", "clarification", "medical_symptom"} and "chưa hiểu" not in reply,
        "multi": "?" in reply and not pending.get("symptom") and not names,
        "unknown_time": not any(x.get("duration") for x in facts.values()) and q.get("field") != "onset",
        "clarify": "?" in reply and not names,
        "pause": bool(paused), "aside": r["primary"] == "off_topic",
        "answer": bool(r["semantic"].get("answer")),
        "no_sleep": "ngủ" not in p.get("impact_area", ""),
        "emotion": bool(re.search("lo|lòng|nghe|buồn|chia sẻ|căng thẳng|cảm giác", reply)),
        "summary": act == "summary" and all(label.lower() in reply for label in
            symptoms_to_vietnamese([k for k, v in t["facts"].items() if v == "present"])),
        "why": bool(re.search("dựa|căn cứ|vì|đặc hiệu", reply)) and "dấu hiệu" in reply,
        "next": act == "interview_help" and bool(re.search("thêm|bổ sung|kể", reply)),
        "return": act in {"assessment", "resume", "context_assessment"},
        "medicine": "thuốc" in reply and not any(k in p for k in ("dose", "drug", "medication")),
        "past": any(x.get("temporal") == "past" for x in facts.values()) or bool(r["historical"]),
        "information": r["primary"] == "health_information", "greet": r["primary"] == "casual"
    }
    for flag in u:
        if flag in checks:
            expect(flag, checks[flag])
        elif flag not in {"other", "urgent", "age_optional"} and not flag.startswith("confirm:"):
            raise ValueError(flag)
    return errors


def run(group, output, chrome=False):
    cases = suite(group)
    rows = evaluate("all", suite=cases, scorer=check)
    with output.open("x", encoding="utf8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    errors = [(r["scenario"], r["turn"], r["errors"]) for r in rows if r["errors"]]
    print(group, len(rows), len(errors), flush=True)
    if chrome:
        def scenarios(cloud):
            for c in cases:
                yield dict(id=c["id"], turns=[
                    dict(text=t["text"], facts={}, reload=i == 2 and c["id"] in ("S536-16", "S536-27"),
                         screenshot=c["id"]+"-t2" if i == 2 else "") for i, t in enumerate(c["turns"], 1)])
        ui = verify(output.with_suffix("").resolve(), False, scenarios_for_run=scenarios, pace_ms=1080)
        for b, r in zip(ui, rows, strict=True):
            if any(b[k] != r[k] for k in ("scenario", "text", "turn", "profile", "facts", "candidates",
                                          "pending", "urgent", "safety", "reply", "dialogue", "primary")):
                errors.append((r["scenario"], r["turn"], ["chrome"]))
    return errors


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("group", choices=("mandatory", "development", "long_dialogues", "holdout", "challenge", "reserve", "validation"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--chrome", action="store_true")
    args = cli.parse_args()
    failures = run(args.group, args.output, args.chrome)
    if failures:
        print(failures)
        raise SystemExit(1)
