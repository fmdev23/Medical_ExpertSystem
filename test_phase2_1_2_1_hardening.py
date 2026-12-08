"""Kiểm thử hồi quy độc lập cho Y-AI Phase 2.1.2.1 Hardening."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app as web
from nlp import DIFFICULTY_SWALLOWING, extract_symptoms_with_context, swallowing_difficulty_state
from test_app import unpack


class HardeningRegressionTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(prefix="yai-hardening-"))
        self.database = str(Path(directory) / "session.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=self.database))
        self.enterContext(patch.dict("os.environ", CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                   DIAGNOSIS_MODEL="disabled"))
        self.addCleanup(web._store_cache.pop, self.database, None)
        self.client = web.app.test_client()

    def send(self, text):
        response = self.client.post("/api/chat", json={"message": text})
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def fresh_send(self, text):
        self.client.post("/api/reset")
        return self.send(text)

    def case(self):
        return self.client.get("/api/case").json

    def assert_swallowing(self, reply, state, *, only_fact=False):
        if only_fact:
            self.assertEqual(set(reply["facts"]), {DIFFICULTY_SWALLOWING})
        self.assertEqual(reply["facts"][DIFFICULTY_SWALLOWING]["state"], state)

    def test_swallowing_difficulty_standalone_and_inability(self):
        for phrase in ("Khó nuốt.", "Nuốt khó.", "Nuốt nước bọt bị vướng.", "Tôi cảm thấy khó nuốt."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertEqual(reply["conversation_intent"], "swallowing_question")
                self.assertFalse(reply["urgent"])
                self.assert_swallowing(reply, "present", only_fact=True)
                self.assertIsNone(reply["followup"])
                self.assertIn("khó trôi", reply["reply"])
                self.assertNotIn("sore_throat", reply["facts"])

        for phrase in ("Nuốt nước miếng không được.", "Không nuốt được.", "Không nuốt nổi.", "Không thể nuốt."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertTrue(reply["urgent"])
                self.assertEqual(reply["safety"]["self_flags"], ["inability_to_swallow"])
                self.assert_swallowing(reply, "present", only_fact=True)
                self.assertIn("115", reply["reply"])

    def test_swallowing_difficulty_with_cooccurring_symptoms(self):
        with_throat = self.fresh_send("Tôi bị đau họng và khó nuốt.")
        self.assertEqual(with_throat["facts"]["sore_throat"]["state"], "present")
        self.assertFalse(with_throat["urgent"])
        self.assertIn("Đau họng", with_throat["symptoms"])
        self.assertIn("khó trôi", with_throat["reply"])

        with_high_fever = self.fresh_send("Tôi bị sốt cao và khó nuốt.")
        self.assertEqual(with_high_fever["facts"]["high_fever"]["state"], "present")
        self.assertEqual(with_high_fever["facts"]["fever"]["state"], "present")
        self.assertEqual(with_high_fever["symptoms"], ["Sốt cao", "Khó nuốt"])
        self.assertFalse(with_high_fever["urgent"])
        self.assertIn("khó trôi", with_high_fever["reply"])

        with_sticking = self.fresh_send("Tôi đau họng, nuốt nước bị vướng.")
        self.assertEqual(with_sticking["facts"]["sore_throat"]["state"], "present")
        self.assertFalse(with_sticking["urgent"])
        self.assertIn("khó trôi", with_sticking["reply"])

        with_inability = self.fresh_send("Tôi sốt, nuốt nước bọt không được.")
        self.assertEqual(with_inability["facts"]["fever"]["state"], "present")
        self.assertTrue(with_inability["urgent"])
        self.assertEqual(with_inability["safety"]["self_flags"], ["inability_to_swallow"])

        with_emotion = self.fresh_send("Tôi lo quá, thấy khó nuốt.")
        self.assertEqual(with_emotion["conversation_intent"], "swallowing_question")
        self.assertFalse(with_emotion["urgent"])

        for phrase in ("Nuốt nước bọt bị đau.", "Nuốt nước bọt thấy rát."):
            with self.subTest(phrase=phrase):
                pain = self.fresh_send(phrase)
                self.assertEqual(pain["facts"]["sore_throat"]["state"], "present")
                self.assertNotIn(DIFFICULTY_SWALLOWING, pain["facts"])
                self.assertFalse(pain["urgent"])
                self.assertNotIn("khó trôi", pain["reply"])

    def test_swallowing_negative_hypothetical_other_past_and_info_controls(self):
        for phrase in ("Tôi không khó nuốt.", "Tôi không bị vướng khi nuốt."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assert_swallowing(reply, "absent", only_fact=True)
                self.assertFalse(reply["urgent"])
                self.assertNotIn("khó trôi", reply["reply"])
                self.assertIsNone(reply["followup"])

        no_pain = self.fresh_send("Tôi không nuốt đau.")
        self.assertEqual(no_pain["facts"]["sore_throat"]["state"], "absent")
        self.assertFalse(no_pain["urgent"])
        self.assertNotIn("khó trôi", no_pain["reply"])

        neg_with_throat = self.fresh_send("Tôi không khó nuốt, chỉ đau họng thôi.")
        self.assertEqual(neg_with_throat["facts"]["sore_throat"]["state"], "present")
        self.assertFalse(neg_with_throat["urgent"])
        self.assertNotIn("khó trôi", neg_with_throat["reply"])

        neg_inability = self.fresh_send("Tôi không phải không nuốt được.")
        self.assertFalse(neg_inability["urgent"])
        self.assertEqual(neg_inability["facts"], {})

        for phrase in ("Nếu tối nay không nuốt được thì sao?", "Nếu bị khó nuốt thì nguy hiểm không?"):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertEqual(reply["primary_intent"], "health_information")
                self.assertEqual(reply["facts"], {})
                self.assertFalse(reply["urgent"])

        other_mild = self.fresh_send("Bạn tôi bị khó nuốt.")
        self.assertEqual(other_mild["facts"], {})
        self.assertFalse(other_mild["urgent"])

        other_unable = self.fresh_send("Bạn tôi không nuốt được.")
        self.assertEqual(other_unable["facts"], {})
        self.assertEqual(other_unable["safety"]["other_person_flags"], ["inability_to_swallow"])
        self.assertFalse(self.case()["urgent"])

        for phrase, state in (
            ("Trước đây tôi khó nuốt nhưng giờ hết rồi.", "resolved"),
            ("Trước đây tôi từng không nuốt được nhưng giờ hết rồi.", None),
        ):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                if state:
                    self.assert_swallowing(reply, state, only_fact=True)
                else:
                    self.assertEqual(reply["facts"], {})
                self.assertFalse(reply["urgent"])
                self.assertNotIn("khó trôi", reply["reply"])

        for phrase in ("Khó nuốt là gì?", "Tôi muốn hỏi về triệu chứng khó nuốt."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertEqual(reply["primary_intent"], "health_information")
                self.assertEqual(reply["conversation_intent"], "information")
                self.assertEqual(reply["facts"], {})
                self.assertFalse(reply["urgent"])

        self.assertIsNone(swallowing_difficulty_state("Tui thấy cái cổ bên trong cứ xót như bị cào mỗi lần nuốt nước miếng nghen."))
        self.assertEqual(extract_symptoms_with_context("Tôi không khó nuốt.")["confirmed"], [])

    def test_fever_lifecycle_matrix_and_sidebar_inference_consistency(self):
        simple = self.fresh_send("Tôi bị sốt.")
        self.assertEqual(simple["symptoms"], ["Sốt"])

        high = self.fresh_send("Tôi bị sốt cao.")
        self.assertEqual(high["symptoms"], ["Sốt cao"])
        self.assertEqual(high["facts"]["fever"]["implied_by"], "high_fever")

        high_cough = self.fresh_send("Tôi bị sốt cao và ho khan.")
        self.assertEqual(set(high_cough["symptoms"]), {"Sốt cao", "Ho"})

        for phrase in ("Tôi sốt cao rồi sau đó sốt nhẹ.", "Tôi sốt cao, giờ chỉ còn sốt nhẹ."):
            with self.subTest(phrase=phrase):
                stepdown = self.fresh_send(phrase)
                self.assertEqual(stepdown["facts"]["fever"]["state"], "present")
                self.assertEqual(stepdown["facts"]["fever"].get("severity"), "low")
                self.assertEqual(stepdown["facts"]["high_fever"]["state"], "resolved")
                self.assertEqual(stepdown["symptoms"], ["Sốt"])
                self.assertEqual(stepdown["resolved"], ["Sốt cao"])
                saved = self.case()
                self.assertEqual(saved["symptoms"], ["Sốt"])
                self.assertEqual(saved["resolved"], ["Sốt cao"])
                self.assertNotIn("Sốt cao: Đang có", saved["summary_text"])
                self.assertIn("Sốt: Đang có", saved["summary_text"])

        ended_from_high = self.fresh_send("Tôi bị sốt cao rồi hết sốt.")
        self.assertEqual(ended_from_high["symptoms"], [])
        self.assertEqual(ended_from_high["resolved"], ["Sốt cao"])

        ended_high = self.fresh_send("Tôi đã hết sốt cao.")
        self.assertEqual(ended_high["symptoms"], [])
        self.assertEqual(ended_high["resolved"], ["Sốt cao"])

        ended_general = self.fresh_send("Tôi không còn sốt nữa.")
        self.assertEqual(ended_general["symptoms"], [])
        self.assertEqual(ended_general["resolved"], ["Sốt"])

        recurrent = self.fresh_send("Tôi bị sốt trở lại.")
        self.assertEqual(recurrent["symptoms"], ["Sốt"])

        mild_not_high = self.fresh_send("Tôi sốt nhẹ chứ không sốt cao.")
        self.assertEqual(mild_not_high["symptoms"], ["Sốt"])
        self.assertEqual(mild_not_high["denied"], ["Sốt cao"])

        neg_high = self.fresh_send("Tôi không bị sốt cao.")
        self.assertEqual(neg_high["denied"], ["Sốt cao"])
        self.assertEqual(neg_high["symptoms"], [])

        hypo = self.fresh_send("Nếu bị sốt cao thì sao?")
        self.assertEqual(hypo["facts"], {})

        past_high = self.fresh_send("Trước đây tôi bị sốt cao.")
        self.assertEqual(past_high["facts"]["high_fever"]["state"], "unknown")
        self.assertEqual(past_high["facts"]["high_fever"]["temporal"], "past")
        self.assertEqual(past_high["symptoms"], [])

        resolved_keep_cough = self.fresh_send("Tôi hết sốt cao nhưng vẫn còn ho.")
        self.assertEqual(resolved_keep_cough["symptoms"], ["Ho"])
        self.assertEqual(resolved_keep_cough["resolved"], ["Sốt cao"])

        escalated = self.fresh_send("Tôi sốt nhẹ, sau đó sốt cao trở lại.")
        self.assertEqual(escalated["symptoms"], ["Sốt cao"])
        self.assertEqual(escalated["facts"]["high_fever"]["state"], "present")
        self.assertEqual(escalated["facts"]["fever"]["implied_by"], "high_fever")
        after_escalated_end = self.send("Tôi đã hết sốt cao.")
        self.assertEqual(after_escalated_end["symptoms"], [])
        self.assertEqual(after_escalated_end["resolved"], ["Sốt cao"])
        self.assertEqual(after_escalated_end["facts"]["fever"]["state"], "resolved")

    def test_multiturn_fever_stepdown_recurrence_and_inference_consistency(self):
        self.fresh_send("Tôi bị đau họng và sốt cao.")
        stepdown = self.send("Giờ chỉ còn sốt nhẹ.")
        self.assertEqual(set(stepdown["symptoms"]), {"Đau họng", "Sốt"})
        self.assertEqual(stepdown["resolved"], ["Sốt cao"])
        self.assertEqual(stepdown["facts"]["high_fever"]["state"], "resolved")
        self.assertEqual(stepdown["facts"]["fever"]["state"], "present")

        assessment = self.send("Vậy cuối cùng tôi bị gì?")
        self.assertEqual(assessment["conversation_intent"], "assessment")
        self.assertNotIn("sốt cao", assessment["reply"].casefold())
        self.assertIn("sốt", assessment["reply"].casefold())

        relapse = self.send("Giờ sốt cao lại rồi.")
        self.assertEqual(set(relapse["symptoms"]), {"Đau họng", "Sốt cao"})
        self.assertEqual(relapse["facts"]["high_fever"]["state"], "present")
        self.assertEqual(relapse["facts"]["fever"]["implied_by"], "high_fever")

        resolved = self.send("Tôi hết sốt rồi.")
        self.assertEqual(resolved["symptoms"], ["Đau họng"])
        self.assertEqual(resolved["resolved"], ["Sốt cao"])
        self.assertEqual(resolved["facts"]["fever"]["state"], "resolved")
        self.assertEqual(resolved["facts"]["high_fever"]["state"], "resolved")

        with self.client.session_transaction() as session:
            session_id = session["sid"]
        persisted = web.get_store().load(session_id)
        self.assertEqual(persisted["facts"], self.case()["facts"])

    def test_age_gate_prompts_only_on_eligible_match_and_respects_decline(self):
        first = self.fresh_send("Tôi bị sốt, ho và đau cơ.")
        self.assertEqual(first["followup"]["field"], "age")
        self.assertEqual(first["results"], [])

        declined = self.send("Tôi chưa muốn nói tuổi.")
        self.assertEqual(declined["conversation_intent"], "age_preference")
        self.assertEqual(self.case()["profile"].get("age_unavailable"), "declined")
        self.assertNotIn("age", self.case()["profile"])

        more = self.send("Tôi còn sổ mũi nữa.")
        self.assertEqual(more["facts"]["runny_nose"]["state"], "present")
        self.assertNotEqual((more.get("followup") or {}).get("field"), "age")
        self.assertEqual(more["results"], [])

    def test_complete_swallowing_failure_requires_current_asserted_evidence(self):
        for phrase, difficulty in (("Tui nuốt cơm không trôi nhưng uống nước được.", True),
                                   ("Tôi đâu có đến mức không nuốt được.", False),
                                   ("Có phải tôi không nuốt được không?", False),
                                   ("Hôm qua không nuốt được, giờ đã nuốt được.", False),
                                   ("Tui khó trôi khi nuốt.", True)):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertFalse(reply["urgent"])
                if difficulty:
                    self.assert_swallowing(reply, "present", only_fact=True)
                else:
                    self.assertEqual(reply["facts"], {})
                self.assertEqual(reply["results"], [])
        for phrase in ("Đau họng đến mức không nuốt nước miếng được.",
                       "Tôi nuốt không được nước bọt.",
                       "Tôi không nuốt được nước bọt. Nếu giờ đã nuốt được?",
                       "Tôi không nuốt được hồi sáng, hiện giờ vẫn vậy."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertIn("inability_to_swallow", reply["safety"]["self_flags"])
                self.assertEqual(reply["results"], [])
                self.assertIn("inability_to_swallow", self.send("Cho tôi xem lại.")["safety"]["self_flags"])

    def test_swallowing_with_breathing_distress_is_scoped(self):
        active = self.fresh_send("Tôi khó nuốt và khó thở.")
        self.assertIn("swallowing_with_breathing_difficulty", active["safety"]["self_flags"])
        self.assertEqual(set(active["symptoms"]), {"Khó nuốt", "Khó thở"})
        negative = self.fresh_send("Tôi khó nuốt nhưng không khó thở.")
        self.assertFalse(negative["urgent"])
        other = self.fresh_send("Ba tui khó nuốt và khó thở.")
        self.assertIn("swallowing_with_breathing_difficulty", other["safety"]["other_person_flags"])
        self.assertFalse(self.case()["urgent"])

    def test_recurrent_or_recovered_water_choking_differs_from_current_obstruction(self):
        recurrent = self.fresh_send("Tui hay sặc nước khi uống, vẫn thở bình thường.")
        self.assertFalse(recurrent["urgent"])
        self.assertIn("cơ sở y tế sớm", recurrent["reply"])
        recovered = self.fresh_send("Tui mới sặc nước nhưng giờ thở bình thường.")
        self.assertFalse(recovered["urgent"])
        acute = self.fresh_send("Tôi bị sặc nước, thở không nổi.")
        self.assertIn("choking_or_airway_obstruction", acute["safety"]["self_flags"])
        for phrase in ("Trước lúc ăn tui vẫn thở bình thường, giờ tui mới sặc nước.",
                       "Tôi bị sặc nước. Nếu giờ thở bình thường thì sao?"):
            with self.subTest(phrase=phrase):
                self.assertIn("choking_or_airway_obstruction", self.fresh_send(phrase)["safety"]["self_flags"])
        foreign_object = self.fresh_send("Tôi đang hóc dị vật.")
        self.assertIn("choking_or_airway_obstruction", foreign_object["safety"]["self_flags"])

    def test_fever_explicitly_less_severe_preserves_other_facts(self):
        first = self.fresh_send("Tui ho khan và sốt cao từ tối qua.")
        self.assertEqual(first["facts"]["high_fever"]["duration"], "từ tối qua")
        less = self.send("Giờ tôi vẫn sốt nhưng không cao nữa.")
        self.assertEqual(set(less["symptoms"]), {"Sốt", "Ho"})
        self.assertEqual(less["resolved"], ["Sốt cao"])
        self.assertNotEqual(less["facts"]["fever"].get("severity"), "low")
        self.assertEqual(less["facts"]["cough"]["quality"], "ho khan")
        conflict = self.fresh_send("Tôi bị sốt cao và sốt nhẹ.")
        self.assertEqual(conflict["processing"]["diagnosis"]["status"], "conflicting_evidence")
        self.assertEqual(conflict["pending_question"]["symptom"], "high_fever")
        self.assertNotIn("Sốt cao", conflict["symptoms"])

    def test_urine_quantity_does_not_become_pain(self):
        for text in ("Tiểu rất ít, khát và chóng mặt.", "Tieu rat it va chong mat."):
            with self.subTest(text=text):
                self.assertNotIn("burning_urination", self.fresh_send(text)["facts"])
        self.assertEqual(self.fresh_send("Tiểu rát và chóng mặt.")["facts"]["burning_urination"]["state"], "present")

    def test_repeated_swallowing_pain_keeps_the_reply_on_topic(self):
        self.fresh_send("Tui đang hơi chóng mặt.")
        self.send("Nuốt nước miếng thấy rát họng.")
        repeated = self.send("Vẫn đau khi nuốt.")
        self.assertIn("cơn đau khi nuốt bắt đầu", repeated["reply"])
        again = self.send("Nuốt nước miếng bị đau.")
        self.assertIn("nguồn nhs", again["reply"].casefold())
        self.assertNotIn("cơn đau khi nuốt bắt đầu", again["reply"])
        self.assertEqual(set(again["symptoms"]), {"Chóng mặt", "Đau họng"})
        self.assertFalse(again["urgent"])

    def test_assessment_preserves_descriptions_and_uncertainty(self):
        self.fresh_send("Tui sốt cao với ho khan.")
        self.send("Đau bụng từng cơn, còn thấy buồn nôn.")
        assessment = self.send("Giờ tui bị bệnh gì vậy?")
        for phrase in ("sốt cao", "ho khan", "đau bụng từng cơn", "buồn nôn", "chưa đủ"):
            self.assertIn(phrase, assessment["reply"].casefold())
        self.assertEqual(assessment["results"], [])
        self.assertNotIn("Sốt", assessment["symptoms"])


if __name__ == "__main__":
    unittest.main()
