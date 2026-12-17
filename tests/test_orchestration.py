"""Hồi quy xuyên lượt qua API và đọc lại từng phiên từ kho kiểm thử."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch

from test_app import unpack, web


def cases():
    path = Path(__file__).with_name("fixtures") / "orchestration.jsonl"
    text = path.read_text(encoding="utf8")
    if hashlib.sha256(text.encode()).hexdigest() != "100c4564d5595571caf7c5b3714c98f5662b7720007e6b8b9ad62641dc6828b7":
        raise ValueError("Tập kiểm tra đã thay đổi")
    return [json.loads(line) for line in text.splitlines()]


def check(spec, result, saved, seen):
    facts = {code: row["state"] for code, row in saved["facts"].items()}
    profile = saved["profile"]
    age = {k: v for k, v in profile.items() if k in ("age", "age_group", "age_unavailable")}
    wanted = spec["age"]
    field = ("age" if isinstance(wanted, int) else
             "age_group" if wanted in ("adult", "minor") else "age_unavailable")
    q = saved["followup"] or {}
    target = q.get("symptom") or q.get("field")
    question = (result.get("followup") or {}).get("text")
    reply = result["reply"].lower()
    checks = {
        "facts": facts == spec["facts"],
        "age": age == ({field: wanted} if wanted is not None else {}),
        "storage": (saved["facts"] == result["facts"] and q == (result["pending_question"] or {})
                    and saved["results"] == result["results"] and saved["messages"][-1]["content"] == result["reply"]),
        "safety": bool(result["urgent"]) == spec.get("urgent", False),
        "repeat": not question or question not in seen,
    }
    if question:
        seen.add(question)
    if "pending" in spec:
        checks["pending"] = target == spec["pending"]
    if "avoid" in spec:
        checks["relevance"] = target != spec["avoid"] and "hắt hơi" not in (question or "").lower()
    if "results" in spec:
        checks["results"] = len(result["results"]) == spec["results"]
    if "reply" in spec:
        checks["content"] = spec["reply"] in reply
    if "time" in spec:
        checks["time"] = spec["time"] in saved["facts"].get("headache", {}).get("duration", "").lower()
    if spec.get("frequency"):
        checks["frequency"] = bool(saved["facts"].get("headache", {}).get("frequency"))
    if spec.get("clarify"):
        checks["clarify"] = "?" in reply and "chưa hiểu rõ ý" not in reply
    if "feel" in spec:
        checks["affect"] = any(item["kind"] == spec["feel"] for item in saved["affect_context"])
    if spec.get("resume"):
        checks["resume"] = (result.get("dialogue", {}).get("action") == "assessment"
                            and target != "age" and bool(re.search(
                                r"có thể|khả năng|chưa đủ|chưa đặc hiệu|phạm vi|thông tin chung", reply)))
    return dict(text=spec["text"], checks=checks, actual=facts, expected=spec["facts"], age=age,
                pending=target, question=question, reply=result["reply"], dialogue=result["dialogue"])


def evaluate(split="all"):
    rows = []
    with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, CHAT_PROVIDER="disabled",
            ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL="disabled"):
        path = str(Path(temp) / "session.sqlite3")
        with patch.dict(web.app.config, TESTING=True, STORE_PATH=path):
            for case in cases():
                if split != "all" and split != case["split"]:
                    continue
                client = web.app.test_client()
                seen = set()
                for i, spec in enumerate(case["turns"], 1):
                    start = perf_counter()
                    result = unpack(client.post("/api/chat", json={"message": spec["text"]}))
                    ms = round(1000 * (perf_counter() - start), 2)
                    row = check(spec, result, client.get("/api/case").json, seen)
                    rows.append(dict(id=case["id"], index=i, split=case["split"], ms=ms, **row))
            web._store_cache.pop(path, None)
    return rows


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        path = str(Path(temp) / "isolated.sqlite3")
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false"))
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=path))
        self.addCleanup(web._store_cache.pop, path, None)
        self.client = web.app.test_client()

    def send(self, text):
        result = unpack(self.client.post("/api/chat", json={"message": text}))
        saved = self.client.get("/api/case").json
        self.assertEqual(result["results"], saved["results"])
        self.assertEqual(result["facts"], saved["facts"])
        return saved

    def test_revision_revokes_previous_adult_result(self):
        first = self.send("Em 25 tuổi, bị ho và sổ mũi.")
        self.assertTrue(first["results"])
        with patch("diagnosis.assess_with_model") as model:
            revised = self.send("À em nói nhầm, chưa đủ 18 tuổi.")
            self.assertEqual(revised["profile"], {"age_group": "minor"})
            self.assertFalse(revised["results"])
            self.assertEqual(first["facts"], revised["facts"])
            self.assertIn("nhi khoa", revised["messages"][-1]["content"])
            model.assert_not_called()

    def test_age_ranges_and_uncertain_retraction(self):
        self.send("Em dưới 18 tuổi, còn đau họng.")
        self.assertEqual(self.client.get("/api/case").json["profile"]["age_group"], "minor")
        self.assertEqual(self.send("Em 20-30 tuổi.")["profile"], {"age_group": "adult", "age_range": [20, 30]})
        self.assertEqual(self.send("Em hai mươi mốt tuổi.")["profile"], {"age": 21})
        self.assertTrue(self.send("Em sổ mũi.")["results"])
        uncertain = self.send("Đính chính, tuổi từ 16 đến 20 tuổi.")
        self.assertEqual(uncertain["profile"], {"age_unavailable": "unsure"})
        self.assertFalse(uncertain["results"])

    def test_unknown_onset_does_not_negate_age_or_symptoms(self):
        for symptom, code in (("đau đầu", "headache"), ("ho", "cough")):
            self.client = web.app.test_client()
            saved = self.send(f"Em 22 tuổi, không nhớ bị {symptom} từ khi nào.")
            self.assertEqual(saved["profile"]["age"], 22)
            self.assertEqual(saved["facts"][code]["state"], "present")
            self.assertNotEqual((saved["followup"] or {}).get("field"), "duration")
        self.assertEqual(self.send("Em không biết có sốt không.")["facts"]["fever"]["state"], "unknown")

    def test_unknown_presence_does_not_mean_denied(self):
        self.send("Tui tiểu buốt với tiểu nhiều.")
        self.send("Tui đang bị gì?")
        saved = self.send("Không nhớ.")
        self.assertEqual(saved["facts"]["fever"]["state"], "unknown")
        self.assertEqual(saved["followup"]["field"], "age")
        self.assertEqual(self.send("Dạ, 25.")["dialogue"]["action"], "assessment")

    def test_ambiguous_answer_and_skip(self):
        self.send("Tui bị ngứa và nổi mẩn.")
        self.send("Tui bị gì?")
        self.assertEqual(self.send("Không phải vậy.")["followup"]["field"], "age")
        self.assertIsNone(self.send("Bỏ qua câu hỏi này.")["followup"])
        self.assertNotIn("age", self.send("22")["profile"])

    def test_approximate_age_keeps_assessment_open(self):
        self.send("Tui đau đầu")
        self.send("Tui bị gì?")
        unsure = self.send("Chắc em khoảng 19 tuổi.")
        self.assertIn("18 tuổi", unsure["messages"][-1]["content"])
        self.assertFalse(unsure["profile"])
        confirmed = self.send("22")
        self.assertEqual(confirmed["profile"]["age"], 22)
        self.assertEqual(confirmed["dialogue"]["action"], "assessment")
        self.assertEqual(confirmed["facts"], unsure["facts"])

    def test_tablet_count_interrupts_age_without_inferring_dose(self):
        self.send("Tui bị nổi mẩn, ngứa da")
        initial = self.send("Tui bị gì?")
        self.assertEqual(initial["followup"]["field"], "age")
        update = self.send("Tui mới uống 3 viên thuốc.")
        self.assertIn("Nếu nghi", update["messages"][-1]["content"])
        self.assertIn("hàm lượng", update["messages"][-1]["content"])
        self.assertEqual(initial["facts"], update["facts"])
        self.assertNotIn("age", self.send("22")["profile"])
        for text in ("Em không uống 2 viên", "Má tui uống 2 viên"):
            self.client = web.app.test_client()
            self.assertNotIn("hàm lượng", self.send(text)["messages"][-1]["content"])


class DialogueTests(unittest.TestCase):
    def test_orchestration(self):
        rows = evaluate()
        self.assertEqual(len(rows), 160)
        for row in rows:
            with self.subTest(case=row["id"], turn=row["index"]):
                self.assertEqual([k for k, v in row["checks"].items() if not v], [], row["text"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "frozen", "all"), default="all")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(evaluate(args.split), stream, indent=2, ensure_ascii=False)
