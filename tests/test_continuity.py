"""Hồi quy hội thoại nhiều lượt và các đối chứng ngoài bộ cố định."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.evaluate_continuity import evaluate, unpack, web


class ConversationTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = str(Path(folder) / "session.sqlite3")
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                     DIAGNOSIS_MODEL="auto"))
        self.enterContext(patch.dict(web.app.config, STORE_PATH=path, TESTING=True))
        self.addCleanup(web._store_cache.pop, path, None)
        self.client = web.app.test_client()

    def send(self, text):
        reply = unpack(self.client.post("/api/chat", json={"message": text}))
        saved = self.client.get("/api/case").json
        self.assertEqual(saved["facts"], reply["facts"])
        self.assertEqual(saved["messages"][-1]["content"], reply["reply"])
        return saved

    def test_conflicting_disjunction_invalidates_assessment(self):
        self.assertTrue(self.send("Em 23 tuổi, bị ho và nghẹt mũi.")["results"])
        after = self.send("Tôi 25 tuổi hoặc là 16 tuổi.")
        self.assertFalse(after["results"])
        self.assertEqual(after["profile"].get("age_unavailable"), "unsure")
        self.assertIsNone(after["profile"].get("age"))
        self.assertEqual(set(after["facts"]), {"cough", "runny_nose"})

    def test_explicit_uncertainty_followed_by_answer(self):
        for text, code, answer, state in (
                ("Tôi không nhớ có ho hay không.", "cough", "Có.", "present"),
                ("Tui không nhớ có đau đầu hay không.", "headache", "Không.", "absent")):
            self.client = web.app.test_client()
            before = self.send(text)
            self.assertEqual(before["facts"][code]["state"], "unknown")
            self.assertEqual(before["followup"]["symptom"], code)
            self.assertEqual(self.send(answer)["facts"][code]["state"], state)

    def test_pause_does_not_confirm_symptom(self):
        self.send("Tôi không nhớ có ho hay không.")
        self.send("Tui buồn quá.")
        self.assertEqual(self.send("Có.")["facts"]["cough"]["state"], "unknown")

    def test_physical_answer_requires_recent_question(self):
        self.assertFalse(self.send("Trong người.")["facts"])
        self.assertFalse(self.send("Tui mệt quá.")["facts"])
        self.assertEqual(self.send("Trong người.")["facts"]["fatigue"]["state"], "present")

    def test_ambiguous_accents_are_not_positive_evidence(self):
        for text in ("Có thể.", "Co the.", "Mệt trong lòng."):
            self.client = web.app.test_client()
            self.send("Tui mệt quá.")
            observed = self.send(text)
            self.assertFalse(observed["facts"], text)
            if "lòng" in text:
                self.assertEqual(observed["dialogue"]["action"], "mental_health")
        self.client = web.app.test_client()
        self.send("Tui mệt quá.")
        self.assertEqual(self.send("Cơ thể.")["facts"]["fatigue"]["state"], "present")

    def test_blinking_and_sleep_are_distinct(self):
        for text in ("Tui không chớp mắt.", "Tui khong chop mat."):
            self.assertNotIn("restlessness", self.send(text)["facts"])
        self.assertEqual(self.send("Tui chẳng chợp mắt.")["facts"]["restlessness"]["state"], "present")

    def test_distinct_onsets(self):
        before = self.send("Tui đau đầu và ho.")
        after = self.send("Hai dấu hiệu bắt đầu ở hai thời điểm khác nhau.")
        self.assertEqual(before["facts"], after["facts"])
        self.assertEqual(after["dialogue"]["action"], "separate_onsets")

    def test_count_is_not_age(self):
        self.send("Em đau bụng.")
        self.send("Em bị gì?")
        report = self.send("Hồi sáng em có uống 2 viên thuốc.")
        self.assertEqual(report["dialogue"]["action"], "medication_quantity")
        self.assertNotIn("age", report["profile"])
        self.assertTrue(report["dialogue"]["pending_paused"])

    def test_frozen_conversations(self):
        rows = evaluate("dev")
        self.assertEqual(len(rows), 273)
        self.assertFalse([(r["scenario"], r["turn"], r["errors"]) for r in rows if r["errors"]])
