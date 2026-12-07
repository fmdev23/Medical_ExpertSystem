"""Hồi quy ngữ cảnh của câu ngắn, thời gian và ranh giới Safety."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app as web
from test_app import unpack


class ConversationReliabilityTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(prefix="yai-phase212-"))
        database = str(Path(directory) / "session.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=database))
        self.enterContext(patch.dict("os.environ", CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false"))
        self.addCleanup(web._store_cache.pop, database, None)
        self.client = web.app.test_client()

    def send(self, text):
        response = self.client.post("/api/chat", json={"message": text})
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def test_temporal_values_are_scoped(self):
        self.send("Tui bị chóng mặt.")
        context = self.send("Chỉ khi vận động.")
        self.assertEqual(context["pending_question"]["field"], "duration")
        turn = self.send("Hai ngày rồi.")
        finding = turn["facts"]["dizziness"]
        self.assertEqual((finding["duration"], finding["time_kind"], finding["circumstance"]),
                         ("Hai ngày", "elapsed", "Chỉ khi vận động"))
        turn = self.send("Tui ho ba lần mỗi ngày.")
        self.assertEqual(turn["facts"]["cough"]["frequency"], "ba lần mỗi ngày")
        self.assertNotIn("duration", turn["facts"]["cough"])

    def test_remote_sign_does_not_start_alert_but_current_report_does(self):
        self.assertFalse(self.send("Hồi đó tui từng ngất xỉu.")["urgent"])
        self.assertTrue(self.send("Nhưng bây giờ tui vừa ngất xỉu.")["urgent"])
        reply = self.send("Vậy tui đang bị sao?")
        self.assertTrue(reply["urgent"])
        self.assertIn("cấp cứu", reply["reply"])
        self.assertFalse(reply["results"])

    def test_unpunctuated_return_to_present_keeps_safety_and_subject(self):
        history = self.send("Năm ngoái tui từng nôn ra máu.")
        self.assertFalse(history["urgent"])
        self.assertEqual(history["facts"]["vomiting"]["temporal"], "past")
        current = self.send("Hồi đó má tui ngất xỉu giờ tui nôn ra máu.")
        self.assertEqual(current["facts"]["vomiting"]["temporal"], "current")
        self.assertEqual(current["facts"]["vomiting"]["state"], "present")
        self.assertEqual(current["safety"]["self_flags"], ["bleeding_or_fainting_sign"])
        self.assertFalse(current["safety"]["other_person_flags"])

    def test_physical_context_disambiguates_choang(self):
        metaphor = self.send("Tui choáng vì giá vàng.")
        self.assertNotIn("dizziness", metaphor["facts"])
        current = self.send("Hôm nay tui bị choáng nhẹ lúc đứng lên.")
        self.assertEqual(current["facts"]["dizziness"]["state"], "present")
        self.assertEqual(current["facts"]["dizziness"]["circumstance"], "lúc đứng lên")
        self.assertNotIn("duration", current["facts"]["dizziness"])

    def test_contextual_questions_are_not_facts(self):
        self.send("Sáng nay tui bị sổ mũi.")
        expected = self.client.get("/api/case").json["facts"]
        reason = self.send("Có phải vì thời tiết không?")
        self.assertEqual(reason["facts"], expected)
        self.assertIn("chưa đủ căn cứ", reason["reply"].casefold())
        summary = self.send("Bạn ghi nhận được gì rồi?")
        self.assertEqual(summary["facts"], expected)
        self.assertIn("tóm tắt", summary["reply"].casefold())
        recap = self.send("Bạn ghi lại những thông tin mình đã báo được không?")
        self.assertEqual(recap["facts"], expected)
        self.assertIn("sổ mũi", recap["reply"].casefold())

    def test_indefinite_time_does_not_set_duration(self):
        self.send("Tui bị đau đầu.")
        response = self.send("Không nhớ.")
        self.assertIn("để trống", response["reply"])
        self.assertNotIn("duration", response["facts"]["headache"])
        self.assertIsNone(response["pending_question"])
