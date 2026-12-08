"""Kiểm thử hồi quy độc lập cho Y-AI Phase 2.1.2.1 Hardening."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app as web
from nlp import extract_symptoms_with_context, swallowing_difficulty_state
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

    def test_swallowing_difficulty_standalone_and_inability(self):
        for phrase in ("Khó nuốt.", "Nuốt khó.", "Nuốt nước bọt bị vướng.", "Tôi cảm thấy khó nuốt."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertEqual(reply["conversation_intent"], "swallowing_question")
                self.assertFalse(reply["urgent"])
                self.assertEqual(reply["facts"], {})
                self.assertIsNone(reply["followup"])
                self.assertIn("khó trôi", reply["reply"])
                self.assertNotIn("sore_throat", reply["facts"])

        for phrase in ("Nuốt nước miếng không được.", "Không nuốt được.", "Không nuốt nổi.", "Không thể nuốt."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertTrue(reply["urgent"])
                self.assertEqual(reply["safety"]["self_flags"], ["inability_to_swallow"])
                self.assertEqual(reply["facts"], {})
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
        self.assertEqual(with_high_fever["symptoms"], ["Sốt cao"])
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
                self.assertFalse(pain["urgent"])
                self.assertNotIn("khó trôi", pain["reply"])

    def test_swallowing_negative_hypothetical_other_past_and_info_controls(self):
        for phrase in ("Tôi không khó nuốt.", "Tôi không bị vướng khi nuốt."):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
                self.assertEqual(reply["facts"], {})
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

        for phrase in (
            "Trước đây tôi khó nuốt nhưng giờ hết rồi.",
            "Trước đây tôi từng không nuốt được nhưng giờ hết rồi.",
        ):
            with self.subTest(phrase=phrase):
                reply = self.fresh_send(phrase)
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


if __name__ == "__main__":
    unittest.main()
