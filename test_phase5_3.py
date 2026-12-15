"""Kiểm thử đường Semantic NLU và trạng thái hội thoại qua Flask."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cloud_api import ApiReply, official_base
import providers
from test_app import unpack, web


def proposed(intent="unknown", subject="none", facts=(), slots=()):
    value = {"intent": intent, "subject": subject, "facts": list(facts), "slots": list(slots)}
    return ApiReply(200, 40, {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]})


class Phase53Tests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(prefix="yai-p53-"))
        db = str(Path(folder) / "qa.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=db))
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="semantic", ALLOW_CLOUD_CHAT="true", DIAGNOSIS_MODEL="disabled",
                                     GROQ_MODEL=providers.GROQ_FOREGROUND_MODEL, GROQ_API_KEY="test-only",
                                     GROQ_BASE_URL=official_base("groq")))
        self.enterContext(patch.dict(providers._failures, {}, clear=True))
        self.addCleanup(web._store_cache.pop, db, None)
        self.client = web.app.test_client()

    def chat(self, text, consent=False):
        reply = self.client.post("/api/chat", json={"message": text, "cloud_consent": consent})
        self.assertEqual(reply.status_code, 200)
        return unpack(reply)

    def test_every_consented_text_reaches_cloud_without_symptom_keyword(self):
        with patch("semantic_cloud.api_request", return_value=proposed()) as api:
            for text in ("buồn quá", "muốn tâm sự", "Chao.", "Chỉ tui học Python.", "ừ", "Có.", "Sáng nay.",
                         "Má tui chỉ hỏi thăm thôi.", "Tui đau đầu và sổ mũi."):
                row = self.chat(text, consent=True)
                self.assertEqual(row["processing"]["semantic"]["status"], "ok", text)
            self.assertEqual(api.call_count, 9)
            self.assertEqual(self.chat("Dạ.")["processing"]["semantic"]["status"], "consent_required")
            self.assertTrue(self.chat("Tui bị đau ngực và khó thở.", consent=True)["urgent"])
            self.assertEqual(api.call_count, 9)

    def test_only_current_text_and_minimum_structured_context(self):
        self.chat("Tui bị đau đầu sáng nay.")
        self.chat("Chuyện riêng A12345 của tui.")
        with patch("semantic_cloud.api_request", return_value=proposed()) as api:
            self.chat("Tên tôi là An, vui lòng gọi 0900000000. Tai tui cộm.", consent=True)
            messages = api.call_args.kwargs["body"]["messages"]
        body = json.loads(messages[1]["content"])
        self.assertIn("Tai tui cộm", body["message"])
        for private in ("A12345", "An,", "0900000000", "đau đầu sáng nay"):
            self.assertNotIn(private, messages[1]["content"])
        self.assertEqual(body["known"], {"headache": "present"})

    def test_model_only_paraphrase_requires_confirmation(self):
        phrase = "Yết hầu như giấy nhám."
        fact = {"code": "sore_throat", "evidence": "Yết hầu như giấy nhám", "state": "present", "subject": "self"}
        with patch("semantic_cloud.api_request", return_value=proposed("medical_symptom", "self", [fact])):
            row = self.chat(phrase, consent=True)
        self.assertFalse(row["facts"])
        self.assertEqual(row["pending_question"]["symptom"], "sore_throat")
        self.assertEqual(self.chat("Có.")["facts"]["sore_throat"]["state"], "present")

    def test_wrong_subject_and_literal_but_unsupported_state_are_ignored(self):
        fact = {"code": "fever", "evidence": "Má tui sốt", "state": "present", "subject": "self"}
        with patch("semantic_cloud.api_request", return_value=proposed("medical_symptom", "self", [fact])):
            result = self.chat("Má tui sốt, còn tui không sốt.", consent=True)
        self.assertEqual(result["facts"]["fever"]["state"], "absent")

    def test_evidence_that_omits_time_negation_cannot_override_context(self):
        slot = {"code": "headache", "field": "onset", "value": "từ sáng", "evidence": "từ sáng"}
        with patch("semantic_cloud.api_request", return_value=proposed("medical_symptom", "self", slots=[slot])):
            result = self.chat("Tui đau đầu, không phải từ sáng.", consent=True)
        self.assertNotEqual(result["facts"]["headache"].get("duration"), "từ sáng")

    def test_403_429_5xx_timeout_and_invalid_json_fall_back(self):
        bad_json = ApiReply(200, 40, {"choices": [{"finish_reason": "stop", "message": {"content": "{"}}]})
        for response, reason in [(ApiReply(code, 10, failure=f"http_{code}"), f"http_{code}") for code in (401, 403, 404, 429, 503)] + [
                (bad_json, "invalid_output"), (ApiReply(None, 10, failure="timeout"), "timeout")]:
            with self.subTest(reason=reason), patch.dict(providers._failures, {}, clear=True), patch("semantic_cloud.api_request", return_value=response):
                row = self.chat("Tui đau đầu.", consent=True)
                self.assertEqual(row["processing"]["semantic"]["status"], reason)
                self.assertEqual(row["facts"]["headache"]["state"], "present")

    def test_reported_trigger_and_progress_are_separate_from_diagnosis(self):
        row = self.chat("Kiểu ăn cay xong nó còn cồn cào ở bụng, lâu lâu thấy buồn nôn nữa á.")
        self.assertEqual(row["facts"]["abdominal_discomfort"]["circumstance"], "ăn cay xong")
        self.assertEqual(row["facts"]["nausea"]["frequency"], "lâu lâu")
        self.assertNotIn("abdominal_pain", row["facts"])
        self.client = web.app.test_client()
        self.chat("Đau đầu hai bên thái dương.")
        self.chat("Mới bị hồi sáng.")
        self.chat("Có lúc chóng mặt nữa.")
        row = self.chat("Giờ đỡ chóng mặt rồi.")
        self.assertEqual(row["facts"]["dizziness"]["trend"], "improving")
        self.assertEqual(row["facts"]["dizziness"]["state"], "present")
        self.assertEqual(row["facts"]["headache"]["location"], "hai bên thái dương")
        self.assertEqual(row["facts"]["headache"]["duration"], "hồi sáng")
        amended = self.chat("Không phải tôi, mẹ tôi mới bị.")
        self.assertEqual(amended["facts"]["dizziness"]["state"], "unknown")
        self.assertEqual(amended["facts"]["headache"]["state"], "present")
        self.assertEqual(self.client.get("/api/case").json["facts"], amended["facts"])
