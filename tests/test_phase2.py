"""Kiểm thử hợp đồng Phase 2 của API và những biên tuổi, facts, Safety."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app as web
from conversation import age_statement
from test_app import unpack


class PhaseTwoTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(prefix="yai-phase2-"))
        database = str(Path(directory) / "test.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=database))
        self.enterContext(patch.dict(os.environ, DIAGNOSIS_MODEL="auto", CHAT_PROVIDER="disabled",
                                     ALLOW_CLOUD_CHAT="false"))
        self.addCleanup(web._store_cache.pop, database, None)
        self.client = web.app.test_client()

    def chat(self, message):
        response = self.client.post("/api/chat", json={"message": message})
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def case(self):
        return self.client.get("/api/case").get_json()

    def test_age_question_survives_new_information_without_repeating(self):
        self.assertIsNotNone(self.chat("Tui ho hai ngày nay.")["pending_question"])
        pending = self.chat("Vậy tui có thể bị gì?")["followup"]
        self.assertEqual(pending["field"], "age")
        extra = self.chat("À đau họng nữa. Tui không sốt.")
        self.assertEqual(extra["pending_question"], pending)
        self.assertIsNone(extra["followup"])
        self.assertEqual(extra["facts"]["sore_throat"]["state"], "present")
        self.assertEqual(extra["facts"]["fever"]["state"], "absent")
        self.chat("Dạ, 22.")
        self.assertEqual(self.case()["profile"]["age"], 22)
        self.assertNotEqual((self.case()["followup"] or {}).get("field"), "age")

    def test_group_does_not_use_fictitious_age_or_skip_exact_age_threshold(self):
        self.chat("Tui trưởng thành rồi.")
        profile = self.case()["profile"]
        self.assertEqual(profile["age_group"], "adult")
        self.assertNotIn("age", profile)
        first = self.chat("Tui tiểu buốt với tiểu nhiều.")
        self.assertEqual(first["processing"]["diagnosis"]["action"], "guidance")
        self.assertEqual(self.chat("Tui 67 tuổi.")["processing"]["diagnosis"]["action"], "same_day")

    def test_age_question_yes_no_and_revoking_eligibility(self):
        self.chat("Tui ho, đau họng và sổ mũi.")
        pending = self.chat("Tui có thể bị bệnh gì?")["pending_question"]
        self.assertTrue(pending["group_confirmation"])
        with patch("diagnosis.assess_with_model") as model:
            self.assertEqual(self.chat("Hổng có.")["results"], [])
            self.assertEqual(self.case()["profile"]["age_group"], "minor")
            self.assertNotIn("age", self.case()["profile"])
            model.assert_not_called()
        self.assertTrue(self.chat("Tui nói nhầm, tui 24 tuổi.")["results"])
        self.assertFalse(self.chat("Tui 14 tuổi.")["results"])
        self.assertEqual(self.case()["results"], [])

    def test_authoritative_age_statements_distinguish_quantity_and_question(self):
        for phrase in ("22", "Tôi ho 22 lần", "Tôi 22 tuổi hả?", "Nếu 22 tuổi thì sao?", "Năm ngoái tui 22 tuổi.",
                       "Đo lại còn 37,4 độ C."):
            with self.subTest(phrase=phrase):
                self.assertEqual(age_statement(phrase, {}, awaiting=False), {})
        self.assertEqual(age_statement("Em 22.", {}, awaiting=True), {"age": 22})
        self.assertEqual(age_statement("Dạ, 22t.", {}, awaiting=True), {"age": 22})
        self.assertEqual(age_statement("Có.", {}, awaiting=True), {})

    def test_declining_and_third_person_age_do_not_interrupt_safety(self):
        self.chat("Má tui 64 tuổi và ho.")
        self.chat("Tuổi tui xin giữ kín.")
        result = self.chat("Ngực tui giờ đau, mà khó thở nữa.")
        self.assertTrue(result["urgent"])
        self.assertIn("chest_pain_with_breathing_difficulty", result["safety"]["flags"])
        self.assertNotIn("cough", self.case()["facts"])
        self.assertEqual(self.case()["profile"]["age_unavailable"], "declined")
        self.assertNotIn("age", self.case()["profile"])

    def test_per_symptom_onset_and_clear_progress(self):
        self.chat("Tui nhức đầu từ sáng.")
        changed = self.chat("Tui còn chóng mặt nãy giờ.")
        self.assertEqual(changed["facts"]["headache"]["duration"], "từ sáng")
        self.assertEqual(changed["facts"]["dizziness"]["duration"], "nãy giờ")
        self.chat("Tui hết chóng mặt rồi.")
        result = self.chat("Nay đỡ hơn chút.")
        self.assertEqual(result["facts"]["headache"]["state"], "present")
        self.assertEqual(result["facts"]["headache"]["trend"], "improving")

    def test_mismatch_is_unknown_and_model_cannot_fabricate_confirmation(self):
        self.chat("Tui 29 tuổi. Tui đang ho, đau họng và sổ mũi.")
        with patch("diagnosis.assess_with_model") as model:
            unclear = self.chat("Tui bị ho. Tui không ho.")
            self.assertEqual(unclear["facts"]["cough"]["state"], "unknown")
            self.assertEqual(unclear["processing"]["diagnosis"]["status"], "conflicting_evidence")
            self.assertFalse(unclear["results"])
            model.assert_not_called()
        self.assertEqual(self.chat("Dạ hổng có.")["facts"]["cough"]["state"], "absent")
        referral = self.chat("Tui đo 40,7 độ C. Tui ho. Tui không ho.")
        self.assertEqual(referral["facts"]["cough"]["state"], "unknown")
        self.assertEqual(referral["processing"]["diagnosis"]["action"], "same_day")
        self.assertEqual(referral["processing"]["diagnosis"]["pattern"], "high_measured_temperature")
        self.assertIsNone(referral["followup"])

    def test_loneliness_and_conversation_closure_keep_distinct_meanings(self):
        initial = self.chat("Nhức đầu nãy giờ.")
        lonely = self.chat("Tui buồn quá, chẳng có ai nghe tui hết.")
        self.assertEqual(lonely["primary_intent"], "emotional_support")
        self.assertNotIn("dịu đi", lonely["reply"])
        self.assertEqual(lonely["facts"], initial["facts"])
        self.assertEqual(lonely["pending_question"], initial["pending_question"])
        frustrated = self.chat("Gần đây chán nản ghê, chẳng ai chịu nghe tôi kể.")
        self.assertEqual(frustrated["primary_intent"], "emotional_support")
        self.assertEqual(frustrated["facts"], initial["facts"])
        self.assertEqual(frustrated["pending_question"], initial["pending_question"])
        improved = self.chat("Tui không còn buồn nữa.")
        self.assertIn("dịu đi", improved["reply"])

    def test_disabled_missing_and_corrupt_checkpoint_use_sourced_rules(self):
        artifact = Path(web.app.config["STORE_PATH"]).with_name("broken.joblib")
        for model, target in (("disabled", artifact), ("auto", artifact), ("auto", artifact.with_name("bad.joblib"))):
            if target.name == "bad.joblib":
                target.write_bytes(b"invalid checkpoint")
            with self.subTest(model=model, target=target.name), patch.dict(os.environ, DIAGNOSIS_MODEL=model), \
                    patch("diagnosis.ARTIFACT", target), patch("providers._request_json") as net:
                self.client.post("/api/reset")
                self.assertIsNone(self.client.get("/api/status").get_json()["disease_model"])
                turn = self.chat("Tui 26 tuổi. Tui sốt, ho, đau cơ và ớn lạnh.")
                self.assertEqual(turn["processing"]["diagnosis"]["provider"], "knowledge_base")
                self.assertEqual(turn["results"][0]["disease"], "influenza")
                net.assert_not_called()
