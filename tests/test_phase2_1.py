"""Hồi quy theo lớp lỗi từng tái hiện qua phiên Flask và Chrome."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app as web
from test_app import unpack


class HardeningTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory(prefix="yai-phase2-1-"))
        self.database = str(Path(temporary) / "sessions.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=self.database))
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                     DIAGNOSIS_MODEL="auto"))
        self.addCleanup(web._store_cache.pop, self.database, None)
        self.client = web.app.test_client()

    def chat(self, text):
        response = self.client.post("/api/chat", json={"message": text})
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def case(self):
        return self.client.get("/api/case").get_json()

    def test_quote_in_reference_does_not_trigger_safety_and_actual_report_does(self):
        reply = self.chat('Hôm nay tui xem trong tài liệu: "đau ngực và khó thở". Cụm này nghĩa là sao?')
        self.assertEqual(reply["facts"], {})
        self.assertEqual(reply["reported_conditions"], [])
        self.assertFalse(reply["urgent"])
        actual = self.chat('Tôi đang "đau ngực và khó thở" thật sự.')
        self.assertTrue(actual["urgent"])
        self.assertIn("chest_pain_with_breathing_difficulty", actual["safety"]["flags"])

    def test_relative_disambiguation_keeps_self_age_facts_and_urgent_separate(self):
        self.chat("Tui 27 tuổi, ho khan và nghẹt mũi.")
        before = self.case()
        self.assertTrue(before["results"])
        for report in ("Con của em ho ra máu.", "Má em đau ngực với khó thở."):
            with self.subTest(report=report):
                turn = self.chat(report)
                saved = self.case()
                self.assertTrue(turn["urgent"])
                self.assertFalse(saved["urgent"])
                self.assertEqual(turn["facts"], before["facts"])
                self.assertEqual(saved["profile"], before["profile"])
                self.assertEqual(turn["results"], saved["results"])
                self.assertEqual(turn.get("pending_question"), saved["followup"])
        self.assertTrue(self.chat("Còn tui vẫn ho.")["results"])

    def test_duration_does_not_spread_to_another_body_part_or_to_guessed_cause(self):
        turn = self.chat("Tui bị đau lưng. Cái đầu nhức từ trưa, bụng đau từ sáng.")
        self.assertEqual(turn["facts"]["headache"]["duration"], "từ trưa")
        self.assertEqual(turn["facts"]["abdominal_pain"]["duration"], "từ sáng")
        self.assertNotIn("duration", turn["facts"]["back_pain"])
        turn = self.chat("Tui nhức đầu chắc do thức khuya tối qua.")
        self.assertEqual(turn["facts"]["headache"]["duration"], "từ trưa")
        self.assertEqual(turn["facts"]["headache"]["state"], "present")
        self.chat("Rát lúc nuốt. Tui đoán do nói nhiều tối qua.")
        self.assertNotEqual(self.case()["profile"].get("duration"), "tối qua")

    def test_denying_a_cause_does_not_deny_the_symptom(self):
        self.chat("Tui nhức đầu và ho.")
        turn = self.chat("Tui lo chuyện học, không phải do đau đầu đâu.")
        self.assertEqual(turn["facts"]["headache"]["state"], "present")
        self.assertEqual(turn["facts"]["cough"]["state"], "present")
        turn = self.chat("Tui không còn đau đầu.")
        self.assertEqual(turn["facts"]["headache"]["state"], "resolved")
        self.chat("Tui lại đau đầu và đau lưng.")
        turn = self.chat("Hiện đầu hết nhức, lưng vẫn đau.")
        self.assertEqual(turn["facts"]["headache"]["state"], "resolved")
        self.assertEqual(turn["facts"]["back_pain"]["state"], "present")

    def test_prior_negation_does_not_erase_the_current_report(self):
        first = self.chat("Trước kia tui bị sổ mũi. Giờ tui đang ho.")
        self.assertEqual(first["facts"]["runny_nose"]["temporal"], "past")
        self.assertEqual(first["facts"]["cough"]["state"], "present")
        after = self.chat("Hồi trước tui không ho, còn hiện nay tui đang ho.")
        self.assertEqual(after["facts"]["cough"]["state"], "present")
        self.assertNotEqual(after.get("processing", {}).get("diagnosis", {}).get("status"), "conflicting_evidence")

    def test_negating_recovery_preserves_current_symptoms(self):
        self.chat("Tui ho và ngứa da.")
        turn = self.chat("Ngứa da bớt chút chứ chưa hết. Tui chưa khỏi ho.")
        self.assertEqual(turn["facts"]["itching"]["state"], "present")
        self.assertEqual(turn["facts"]["cough"]["state"], "present")
        turn = self.chat("Giờ hết ngứa da rồi. Tui không còn ho.")
        self.assertEqual(turn["facts"]["itching"]["state"], "resolved")
        self.assertEqual(turn["facts"]["cough"]["state"], "resolved")

    def test_correction_marker_does_not_erase_another_contradiction(self):
        response = self.chat("Tui đã sốt. Tui không sốt. Ý tui là bây giờ đang đau họng.")
        self.assertEqual(response["facts"]["fever"]["state"], "unknown")
        self.assertEqual(response["facts"]["sore_throat"]["state"], "present")
        self.assertEqual(response["results"], [])
        corrected = self.chat("Tôi nói nhầm là có sốt. Thật ra tôi không sốt.")
        self.assertEqual(corrected["facts"]["fever"]["state"], "absent")

    def test_stool_frequency_and_retraction_are_distinct_from_constipation(self):
        self.chat("Tôi 33 tuổi, đang đau bụng nhẹ.")
        first = self.chat("Tui không đi cầu thường.")
        self.assertNotIn("constipation", first["facts"])
        self.assertNotIn("diarrhea", first["facts"])
        self.assertEqual(self.case()["profile"]["bowel_frequency"], "ít")
        self.assertNotIn("Bạn có thấy phân thay đổi", self.chat("Đi cầu ít mà không thấy phân lỏng.")["reply"])
        loose = self.chat("Có đi ngoài phân lỏng.")
        self.assertEqual(loose["facts"]["diarrhea"]["state"], "present")
        self.assertEqual(loose["results"][0]["disease"], "gastroenteritis")
        fixed = self.chat("Tui nói lộn, chưa đi cầu lần nào.")
        self.assertEqual(fixed["facts"]["abdominal_pain"], loose["facts"]["abdominal_pain"])
        self.assertEqual(fixed["facts"]["diarrhea"]["state"], "unknown")
        self.assertEqual(fixed["results"], [])
        self.assertNotIn("constipation", fixed["facts"])
        with closing(sqlite3.connect(self.database)) as db:
            stored = json.loads(db.execute("SELECT data FROM sessions").fetchone()[0])
        self.assertEqual(stored["facts"], self.case()["facts"])
        self.assertEqual(stored["last_results"], self.case()["results"])

    def test_abdominal_template_does_not_add_nausea_or_repeat_after_head_complaint(self):
        first = self.chat("Bụng tui đau nhẹ.")
        self.assertEqual(first["facts"]["abdominal_pain"]["state"], "present")
        self.assertNotIn("đau bụng kèm buồn nôn", first["reply"].casefold())
        second = self.chat("Đầu tui bắt đầu nhức nữa.")
        self.assertIn("đau đầu", second["reply"].casefold())
        self.assertNotIn("đau bụng có nhiều nguyên nhân", second["reply"].casefold())
        self.assertEqual(second["facts"]["abdominal_pain"], first["facts"]["abdominal_pain"])

    def test_request_edges_leave_session_usable(self):
        for invalid in ("", "  \t", "á" * 2001):
            self.assertEqual(self.client.post("/api/chat", json={"message": invalid}).status_code, 400)
        for text in ("😕", "…", "ok", "ừm", "Chỉ là ví dụ về tiếng Việt. " * 55):
            self.assertFalse(self.chat(text)["urgent"])
        self.assertEqual(self.chat("Tui hổng sốt.")["facts"]["fever"]["state"], "absent")

    def test_information_detour_keeps_the_current_referral(self):
        self.chat("Tui bị tiểu buốt và đau hông lưng.")
        answer = self.chat("Cảm lạnh có lây không?")
        self.assertEqual(answer["processing"]["diagnosis"]["action"], "same_day")
        self.assertIn("khám trong ngày", answer["reply"])
        self.assertEqual(answer["facts"]["flank_pain"]["state"], "present")
