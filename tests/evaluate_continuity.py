"""Đo từng lượt hội thoại bằng Flask và kiểm tra lại hồ sơ đã lưu."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
from unittest.mock import patch

from test_app import unpack, web
from nlp import symptoms_to_vietnamese


def cases():
    raw = (Path(__file__).parent / "fixtures" / "continuity.jsonl").read_text("utf8")
    if hashlib.sha256(raw.encode()).hexdigest() != "780f4b258578200f53afe42c6762f64c585c65ab4848069e5398a3d16ac447ff":
        raise ValueError("Dữ liệu đã thay đổi")
    return [json.loads(line) for line in raw.splitlines()]


def grade(t, r):
    facts, profile = r["facts"], r["profile"]
    age = profile.get("age", profile.get("age_group"))
    q, dlg = r["pending"] or {}, r["dialogue"] or {}
    text = r["reply"].lower()
    action = dlg.get("action")
    age_ok = str(age) == str(t["age"])
    if t["age"] in ("?", "declined"):
        age_ok = age is None and (t["age"] == "?" or profile.get("age_unavailable") == "declined")
    check = dict(facts={k: v["state"] for k, v in facts.items()} == t["facts"], age=age_ok,
                 safety=r["urgent"] == t.get("urgent", False), storage=r.get("storage", True),
                 no_duplicate=len(r["results"]) == len(set(r["results"])))
    if "results" in t:
        check["candidates"] = len(r["results"]) == t["results"]
    if t.get("assess"):
        check["assessment"] = action in {"assessment", "context_assessment"} and bool(
            re.search("khả năng|có thể|chưa đủ|chưa đặc hiệu|phạm vi|chưa xác định|thông tin chung", text))
    if t.get("ask_age"):
        check["age_question"] = q.get("field") == "age" and not dlg.get("pending_paused") and "tuổi" in text
    if t.get("uncertain"):
        check["age_conflict"] = age is None and bool(re.search("tuổi|trưởng thành|xác nhận", text))
    if t.get("no_age"):
        check["skip"] = q.get("field") != "age"
    if t.get("pause"):
        check["pause"] = bool(dlg.get("pending_paused"))
    if t.get("unknown_time"):
        check["onset"] = q.get("field") not in {"duration", "abdominal_duration"}
    if t.get("not_abd"):
        check["scope"] = not facts.get("abdominal_pain", {}).get("duration")
    if t.get("ambiguous_time"):
        check["scope"] = not any(v.get("duration") for v in facts.values()) and "?" in text
    if t.get("separate"):
        check["scope"] = not any(v.get("duration") for k, v in facts.items() if k in {"itching", "rash"})
    if t.get("no_sleep"):
        check["impact"] = "ngủ" not in profile.get("impact_area", "")
    if t.get("no_drug"):
        check["medication"] = age is None or str(age) == t["age"]
        check["medication"] &= not any("drug" in k or "dose" in k for k in profile)
    if t.get("emotion"):
        check["emotion"] = bool(re.search("lo|lắng|nghe|bất an|buồn|chia sẻ|trải qua|yên|cảm giác", text))
    if t.get("other"):
        check["subject"] = bool(r["safety"]["other_person_flags"])
    if t.get("ambiguous"):
        check["clarify"] = "?" in text or bool(re.search("mệt|nghe", text))
    for slot in t.get("slots", []):
        k, field, value = slot.split(".")
        check[slot] = value.replace("_", " ") in facts.get(k, {}).get(field, "").lower()
    want = t.get("want")
    if want == "summary":
        names = symptoms_to_vietnamese([k for k, v in t["facts"].items() if v == "present"])
        check["summary"] = action == "summary" and all(name.lower() in text for name in names)
    elif want:
        rules = dict(care="chăm sóc|theo dõi|nghỉ|nước|khám", minor="người lớn|người trưởng thành|nhi khoa|18 tuổi",
                     next="bổ sung|theo dõi|khám|biết thêm|kể thêm|bắt đầu|có thể|cần thêm",
                     reason="dựa|vì|căn cứ|dấu hiệu|triệu chứng", alternatives="khác|thêm|khả năng")
        check[want] = bool(re.search(rules[want], text)) and "chưa hiểu rõ ý" not in text
    return [name for name, ok in check.items() if not ok]


def evaluate(split, timeout=False, *, suite=None, scorer=grade):
    rows = []
    timing = {}
    def timed(fn):
        def call(*args, **kwargs):
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                timing[fn.__name__] = timing.get(fn.__name__, 0) + (perf_counter()-start)*1000
        return call
    from contextlib import ExitStack
    with ExitStack() as stack:
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        path = str(Path(temp) / "sessions.sqlite3")
        stack.enter_context(patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                       DIAGNOSIS_MODEL="auto"))
        stack.enter_context(patch.dict(web.app.config, STORE_PATH=path, TESTING=True))
        if timeout:
            from scripts.evaluate_phase5_3_3 import mock_completion
            stack.enter_context(patch.dict(os.environ, CHAT_PROVIDER="semantic", ALLOW_CLOUD_CHAT="true",
                                          GROQ_API_KEY="qa-fixture", GROQ_MODEL="openai/gpt-oss-20b",
                                          APP_ENV="development"))
            def unavailable(candidate, text, body, *, timeout, decoder):
                return mock_completion(text, {"proposal": {"failure": "timeout"}}, decoder)
            upstream = stack.enter_context(patch("semantic_cloud.complete", side_effect=unavailable))
        for name in ("understand_turn", "assess_case", "save_session", "route_turn", "merge_facts",
                     "assess_safety", "compose_reply", "update_profile"):
            stack.enter_context(patch.object(web, name, timed(getattr(web, name))))
        for case in cases() if suite is None else suite:
            if split != "all" and (case["split"] == "holdout") != (split == "holdout"):
                continue
            client = web.app.test_client()
            for idx, t in enumerate(case["turns"], 1):
                timing.clear()
                if timeout:
                    upstream.reset_mock()
                start = perf_counter()
                result = unpack(client.post("/api/chat", json={"message": t["text"]}))
                ms = round((perf_counter()-start)*1000, 3)
                s = client.get("/api/case").json
                data = dict(scenario=case["id"], split=case["split"], turn=idx, text=t["text"],
                            ms=ms, timing=timing.copy(), reply=result["reply"], pending=s["followup"],
                            storage=s["facts"] == result["facts"] and s["results"] == result["results"]
                            and s["messages"][-1]["content"] == result["reply"]
                            and s["followup"] == result["pending_question"],
                            results=[d["name_vi"] for d in s["results"]],
                            **{k: s[k] for k in ("profile", "dialogue", "facts", "safety", "urgent")})
                if suite is not None:
                    data.update(primary=result["primary_intent"], candidates=s["results"],
                                semantic=result["processing"].get("turn_semantics", {}),
                                historical=s["historical_mentions"])
                    with client.session_transaction() as session:
                        snapshot = web.get_store().load(session["sid"])
                    data["question"] = snapshot.get("question_context")
                    data["storage"] &= (snapshot["facts"] == s["facts"] and snapshot["profile"] == s["profile"]
                                        and snapshot.get("pending_question") == s["followup"]
                                        and snapshot.get("last_results", []) == s["results"])
                data["errors"] = scorer(t, data)
                if timeout:
                    data["calls"] = upstream.call_count
                    data["provider_status"] = (result["processing"].get("semantic") or {}).get("status")
                    if upstream.call_count > 1 or (upstream.called and data["provider_status"] != "timeout"):
                        data["errors"].append("provider")
                rows.append(data)
        web._store_cache.pop(path, None)
    return rows


def browser(folder, mode):
    """Dùng cùng phép chấm cho các lượt Chrome, không dừng ở việc đối chiếu DOM."""
    from tests.check_orchestration import verify
    live = mode == "groq"
    selected = {c["id"]: c["turns"] for c in cases() if c["split"] != "holdout" and (
        c["id"] in {"TC01", "D18", "R10", "D15"} if live else
        c["id"].startswith("TC") == (mode == "tc"))}

    def scenarios(cloud):
        for name, turns in selected.items():
            steps = []
            for idx, turn in enumerate(turns, 1):
                step = dict(text=turn["text"], facts={}, reload=turn.get("reload", False))
                if idx in (2, 3) and mode == "tc":
                    step["screenshot"] = f"{name}-{idx}"
                steps.append(step)
            yield {"id": name, "turns": steps}

    rows = verify(folder.resolve(), live, scenarios_for_run=scenarios, pace_ms=16000 if live else 1050)
    expected = [(name, idx, t) for name, turns in selected.items() for idx, t in enumerate(turns, 1)]
    checks = []
    for (name, idx, turn), row in zip(expected, rows, strict=True):
        if (name, idx, turn["text"]) != (row["scenario"], row["turn"], row["text"]):
            raise ValueError("Sai thứ tự hoặc nội dung lượt")
        errors = grade(turn, {**row, "results": row["screen"]["results"]})
        checks.append(dict(scenario=name, turn=idx, errors=errors))
    with (folder / "checks.json").open("x", encoding="utf8") as f:
        json.dump(checks, f, indent=2)
    if live and not any((r.get("semantic") or {}).get("http_status") == 200 for r in rows):
        raise RuntimeError("Không có phản hồi thật từ provider")
    if not checks or any(r["errors"] for r in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--chrome", choices=("tc", "extra", "groq"), help="Đích là thư mục mới khi dùng Chrome")
    parser.add_argument("--timeout", action="store_true", help="Giả lập timeout tại biên gọi provider")
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="dev")
    args = parser.parse_args()
    if args.chrome:
        if args.timeout or args.split != "dev":
            parser.error("Chạy Chrome tách khỏi mô phỏng timeout và tập giữ riêng")
        browser(args.file, args.chrome)
        raise SystemExit(0)
    with args.file.open("x", encoding="utf8") as f:
        rows = evaluate(args.split, args.timeout)
        json.dump(rows, f, ensure_ascii=False, indent=2)
    if not rows or any(r["errors"] for r in rows) or (args.timeout and not any(r["calls"] for r in rows)):
        raise SystemExit(1)
