import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import app
from test_app import unpack


class PhaseOneTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(app.config, TESTING=True, STORE_PATH=str(Path(temp) / "phase1.sqlite3")))
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false"))
        self.client = app.test_client()

    def chat(self, text, **kwargs):
        response = self.client.post("/api/chat", json={"message": text}, **kwargs)
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def test_safety_works_even_with_wrong_route(self):
        with patch("app.route_turn", return_value=("off_topic", "off_topic")), patch("diagnosis.assess_with_model") as model:
            answer = self.chat("Chào nhé. Giờ tui đau ngực và khó thở.")
            self.assertIn("chest_pain_with_breathing_difficulty", answer["safety"]["flags"])
            self.assertTrue(self.chat("Đá bóng vui quá!")["urgent"])
            model.assert_not_called()

    def test_warning_scope_and_time(self):
        for message in ("Tôi không bị ngất.", "Hôm nay tui bị ngạt mũi.",
                        "Méo miệng là gì?", "Tôi không muốn sống ở thành phố nữa."):
            with self.subTest(message=message):
                self.assertFalse(self.chat(message)["urgent"])
        self.assertTrue(self.chat("Hôm qua tui bị ngất, hiện tại vẫn còn chóng mặt.")["urgent"])
        self.client.post("/api/reset")
        answer = self.chat("Cúm là gì? Miệng tui tự nhiên bị méo miệng.")
        self.assertIn("acute_neurological_or_consciousness_sign", answer["safety"]["flags"])

    def test_report_inside_health_question_still_reaches_safety(self):
        answer = self.chat("Tui muốn hỏi về cúm vì đang đau ngực và khó thở.")
        self.assertIn("chest_pain_with_breathing_difficulty", answer["safety"]["flags"])
        self.assertEqual({code: fact["state"] for code, fact in answer["facts"].items()},
                         {"chest_pain": "present", "shortness_of_breath": "present"})
        self.client.post("/api/reset")
        answer = self.chat("Tui buồn, miệng tui bị méo rồi.")
        self.assertIn("acute_neurological_or_consciousness_sign", answer["safety"]["flags"])

    def test_general_question_about_a_symptom_is_not_a_self_report(self):
        answer = self.chat("Đau đầu có nguy hiểm không?")
        self.assertEqual(answer["primary_intent"], "health_information")
        self.assertEqual(answer["facts"], {})
        self.assertIsNone(answer["pending_question"])

    def test_direct_safety_answer_is_not_a_medical_fact(self):
        initial = self.chat("Tôi 36 tuổi, tiểu buốt và tiểu nhiều.")
        side = self.chat("Em thấy tuyệt vọng.")
        self.assertFalse(side["urgent"])
        self.assertEqual(side["pending_question"], initial["pending_question"])
        answer = self.chat("Có.")
        self.assertTrue(answer["urgent"])
        self.assertEqual(answer["facts"], initial["facts"])
        self.assertIn("self_harm_risk", answer["safety"]["flags"])

    def test_unclear_safety_answer_stays_with_the_safety_question(self):
        initial = self.chat("Tui 36 tuổi, tiểu buốt và tiểu nhiều.")
        self.chat("Tui thấy tuyệt vọng.")
        uncertain = self.chat("Ừ.")
        self.assertIn("làm đau bản thân", uncertain["reply"])
        self.assertEqual(uncertain["pending_question"], initial["pending_question"])
        confirmed = self.chat("Dạ, có nghen.")
        self.assertIn("self_harm_risk", confirmed["safety"]["flags"])
        self.assertEqual(confirmed["facts"], initial["facts"])

    def test_explicit_dialect_denial_answers_the_safety_question_only(self):
        initial = self.chat("Tui 36 tuổi, tiểu buốt và tiểu nhiều.")
        self.chat("Tui thấy tuyệt vọng.")
        answer = self.chat("Dạ hổng có nghen.")
        self.assertEqual(answer["primary_intent"], "emotional_support")
        self.assertFalse(answer["urgent"])
        self.assertEqual(initial["pending_question"], answer["pending_question"])
        self.assertEqual(initial["facts"], answer["facts"])

    def test_unknown_and_underage_skip_adult_inference(self):
        with patch("diagnosis.assess_with_model") as model:
            self.assertFalse(self.chat("Tui ho, sốt và đau họng.")["results"])
            self.assertNotIn("age", self.client.get("/api/case").json["profile"])
            self.assertEqual(self.chat("16")["results"], [])
            self.assertEqual(self.client.get("/api/case").json["profile"]["age"], 16)
            model.assert_not_called()

    def test_uncertain_question_does_not_set_age(self):
        answer = self.chat("Tui ho và sổ mũi. Tôi 25 tuổi hả?")
        self.assertEqual(answer["results"], [])
        self.assertNotIn("age", self.client.get("/api/case").json["profile"])
        answer = self.chat("Vậy tôi có thể bị gì?")
        self.assertEqual(answer["pending_question"]["field"], "age")
        self.chat("25?")
        self.assertNotIn("age", self.client.get("/api/case").json["profile"])
        answer = self.chat("Tui 26 tuổi và không bị sốt.")
        self.assertEqual(self.client.get("/api/case").json["profile"]["age"], 26)
        self.assertEqual(answer["facts"]["fever"]["state"], "absent")

    def test_side_turn_and_ambiguous_answer_keep_the_medical_question(self):
        initial = self.chat("Tui 36 tuổi, tiểu buốt và tiểu nhiều.")
        for text in ("Tui cô đơn.", "Có.", "Có.", "Dạ hổng có nghen."):
            turn = self.chat(text)
            self.assertEqual(turn["pending_question"], initial["pending_question"])
            self.assertEqual(turn["facts"], initial["facts"])
        self.assertEqual(self.chat("Tui không bị sốt.")["facts"]["fever"]["state"], "absent")

    def test_timestamp_in_side_conversation_keeps_the_recorded_onset(self):
        initial = self.chat("Tui bị đau đầu nhẹ từ sáng, mà hổng có sốt.")
        for text, intent in (
                ("Bữa nay tui rầu quá, đi làm về không có ai để kể chuyện.", "emotional_support"),
                ("Bữa nay tui về nhà sớm với ghé chợ.", "unknown")):
            answer = self.chat(text)
            self.assertEqual(answer["primary_intent"], intent)
            self.assertEqual(answer["facts"], initial["facts"])
            self.assertEqual(answer["pending_question"], initial["pending_question"])
            self.assertEqual(self.client.get("/api/case").json["profile"]["duration"], "từ sáng")

    def test_legacy_cookie_migrates_only_once_and_reset_is_scoped(self):
        self.chat("Tôi đau ngực và khó thở.")
        tab_a = {"X-YAI-Tab": "a" * 32}
        tab_b = {"X-YAI-Tab": "b" * 32}
        self.assertTrue(self.client.get("/api/case", headers=tab_a).json["urgent"])
        self.assertFalse(self.client.get("/api/case", headers=tab_b).json["urgent"])
        self.chat("Tui đau họng.", headers=tab_b)
        self.client.post("/api/reset", headers=tab_b)
        self.assertTrue(self.client.get("/api/case", headers=tab_a).json["urgent"])
        self.assertFalse(self.client.get("/api/case", headers=tab_b).json["facts"])
        other_browser = app.test_client()
        self.assertFalse(other_browser.get("/api/case", headers=tab_a).json["urgent"])
