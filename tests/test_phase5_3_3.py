"""Hồi quy độc lập cho hợp nhất ngữ nghĩa, trạng thái và cách diễn đạt."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from response_plan import plan_response, render_response
from scripts.evaluate_phase5_3_3 import mock_completion
from test_app import unpack, web


class SemanticIntegrationTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(web.app.config, {"TESTING": True, "STORE_PATH": str(Path(directory) / "qa.sqlite3")}))
        self.enterContext(patch.dict(os.environ, {"APP_ENV": "development", "CHAT_PROVIDER": "disabled",
                                                 "ALLOW_CLOUD_CHAT": "false", "GROQ_MODEL": "openai/gpt-oss-20b",
                                                 "GROQ_API_KEY": "qa-fixture", "DIAGNOSIS_MODEL": "disabled"}))
        self.enterContext(patch.dict("providers._failures", {}, clear=True))
        self.client = web.app.test_client()

    def send(self, text):
        return unpack(self.client.post("/api/chat", json={"message": text}))

    def semantic(self, proposal):
        self.enterContext(patch.dict(os.environ, {"CHAT_PROVIDER": "semantic", "ALLOW_CLOUD_CHAT": "true"}))
        return self.enterContext(patch("semantic_cloud.complete",
                                      side_effect=lambda _model, text, _body, *, timeout, decoder:
                                      mock_completion(text, {"proposal": proposal}, decoder)))

    def test_two_semantic_reports_complement_a_local_symptom(self):
        self.semantic({"facts": [["restlessness", "present", "self", "đêm nằm mà không vào được giấc"],
                                 ["loss_of_appetite", "present", "self", "chẳng thiết ăn uống gì"]],
                       "affect": [["anxiety", "trong dạ tui cứ chẳng yên"]]})
        row = self.send("Tui ho suốt, đêm nằm mà không vào được giấc, chẳng thiết ăn uống gì, trong dạ tui cứ chẳng yên.")
        self.assertEqual(set(row["facts"]), {"cough", "restlessness", "loss_of_appetite"})
        turn = row["processing"]["turn_semantics"]
        self.assertEqual({item["kind"] for item in turn["affect"]}, {"anxiety"})
        self.assertEqual({item["code"] for item in turn["transitions"] if item["source"] == "groq"},
                         {"restlessness", "loss_of_appetite"})
        self.assertEqual(self.client.get("/api/case").json["affect_context"][0]["source"], "groq")

    def test_verbatim_candidate_does_not_override_subject_or_polarity(self):
        self.semantic({"facts": [["rash", "present", "self", "nổi mẩn đỏ"],
                                 ["restlessness", "present", "self", "má tui chẳng chợp mắt nổi"],
                                 ["fever", "present", "self", "sốt"]]})
        row = self.send("Tui không nổi mẩn đỏ. Hồi trước má tui chẳng chợp mắt nổi. Còn tui cũng không sốt.")
        self.assertEqual({code: fact["state"] for code, fact in row["facts"].items()}, {"rash": "absent", "fever": "absent"})

    def test_literal_citation_and_hypothesis_are_not_reports(self):
        self.semantic({"facts": [["restlessness", "present", "self", "chẳng chợp mắt nổi"]],
                       "affect": [["anxiety", "trong lòng không yên"]]})
        row = self.send("Tui đọc thấy cụm 'chẳng chợp mắt nổi' ở đâu đó. Nếu trong lòng không yên thì làm gì?")
        self.assertFalse(row["facts"])
        self.assertFalse(row["processing"]["turn_semantics"]["affect"])

    def test_uncertain_linked_symptoms_preserve_safety(self):
        call = self.semantic({})
        row = self.send("Tui nghĩ mình bị khó thở và đau ngực.")
        self.assertEqual({code: fact["state"] for code, fact in row["facts"].items()},
                         {"shortness_of_breath": "unknown", "chest_pain": "unknown"})
        self.assertTrue(row["urgent"])
        self.assertIn("chest_pain_with_breathing_difficulty", row["safety"]["self_flags"])
        call.assert_not_called()

    def test_future_fear_keeps_emotion_and_does_not_trigger_urgent(self):
        row = self.send("Tui sợ mình sẽ bị đau ngực khi thi.")
        self.assertFalse(row["facts"])
        self.assertFalse(row["urgent"])
        self.assertEqual([a["kind"] for a in row["processing"]["turn_semantics"]["affect"]], ["fear"])

    def test_affect_does_not_erase_an_independent_sleep_report(self):
        row = self.send("Tui ho, khó ngủ và trong lòng bồn chồn không yên. Tui thấy lo âu quá.")
        self.assertEqual(set(row["facts"]), {"cough", "restlessness"})
        self.assertIn("khó ngủ", row["reply"].lower())
        self.assertEqual([item["kind"] for item in row["processing"]["turn_semantics"]["affect"]], ["anxiety"])

    def test_affect_present_then_resolved_and_expired(self):
        first = self.send("Tui buồn quá, giờ nên làm gì?")
        self.assertEqual(first["processing"]["turn_semantics"]["affect"][0]["kind"], "sadness")
        self.send("Tui còn buồn vì bài thi.")
        self.send("Tui đã hết buồn rồi, cảm ơn nha.")
        case = self.client.get("/api/case").json
        self.assertFalse(case["affect_context"])
        self.assertIn("resolved", [item["change"] for item in case["affect_events"]])
        self.send("Tui thấy bất an quá.")
        for text in ("Chào bạn nha.", "Cảm ơn nghen.", "Tui đau họng.", "Từ sáng nay.", "Tui không sốt."):
            self.send(text)
        snapshot = self.client.get("/api/case").json
        self.assertFalse(snapshot["affect_context"])
        self.assertTrue(any(item["kind"] == "anxiety" and item["change"] == "expired" for item in snapshot["affect_events"]))

    def test_history_remains_separate_when_current_symptom_already_exists(self):
        self.send("Tôi đang ho khan.")
        later = self.send("Năm ngoái tôi cũng từng ho.")
        self.assertEqual(later["facts"]["cough"]["state"], "present")
        snapshot = self.client.get("/api/case").json
        self.assertEqual([(item["code"], item["turn"]) for item in snapshot["historical_mentions"]], [("cough", 2)])

    def test_external_wording_leaves_the_clinical_plan_unchanged(self):
        clinical = "Mình đã ghi nhận đau đầu. Bạn thấy đau đầu từ khi nào?"
        plan = plan_response(clinical, "Mình hiểu bạn đang lo.", ["worry"], physical=True)
        reply, accepted = render_response(plan, "Bạn bị u não. Uống thuốc ngay nhé.")
        self.assertFalse(accepted)
        self.assertEqual(reply, f"{plan.default_opening} {clinical}")
        alternative = plan.openings[-1]
        self.assertEqual(render_response(plan, alternative), (alternative + " " + clinical, True))


if __name__ == "__main__":
    unittest.main()
