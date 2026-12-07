"""Hồi quy Release Candidate và các trường hợp oracle có thể chấm nhầm."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app as web
import assertion_model
from scripts.evaluate_phase2_1 import catalogue_row, evaluate
from scripts.evaluate_phase2_1_1 import decode_response, response_checks, sqlite_snapshot


class ReleaseCandidateTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(prefix="yai-release-unit-"))
        self.database = Path(directory) / "test.sqlite3"
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=str(self.database)))
        self.enterContext(patch.dict("os.environ", CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                     DIAGNOSIS_MODEL="disabled"))
        self.addCleanup(web._store_cache.pop, str(self.database), None)
        self.client = web.app.test_client()

    def send(self, text):
        response = self.client.post("/api/chat", json={"message": text})
        self.assertEqual(response.status_code, 200)
        return decode_response(response)

    def test_specific_negative_keeps_general_symptom_and_only_own_facts(self):
        first, _ = self.send("Tui 29 tuổi, tui ho, sốt, đau cơ và ớn lạnh.")
        self.assertEqual(first["results"][0]["disease"], "influenza")
        turn, protocol = self.send("Con em ho ra máu, còn em vẫn ho.")
        self.assertEqual(protocol, "sse")
        self.assertEqual(turn["safety"]["other_person_flags"], ["blood_in_sputum"])
        self.assertEqual(turn["safety"]["self_flags"], [])
        self.assertFalse(turn["results"])
        self.assertNotIn("blood_in_sputum", turn["facts"])
        case = self.client.get("/api/case").json
        self.assertEqual(case["safety"], turn["safety"])
        self.assertFalse(case["urgent"])
        self.assertFalse(case["results"])
        turn, _ = self.send("Tui không ho ra máu, chỉ ho thường.")
        self.assertEqual(turn["facts"]["cough"]["state"], "present")
        self.assertEqual(turn["facts"]["blood_in_sputum"]["state"], "absent")
        self.assertFalse(turn["urgent"])
        turn, _ = self.send("Vậy tình trạng của tui bây giờ ra sao?")
        self.assertEqual(turn["results"][0]["disease"], "influenza")

    def test_dual_warning_keeps_both_scopes_even_with_the_same_flag(self):
        turn, _ = self.send("Tui ho ra máu, còn chị tui cũng ho ra máu.")
        self.assertEqual(turn["safety"]["self_flags"], ["blood_in_sputum"])
        self.assertEqual(turn["safety"]["other_person_flags"], ["blood_in_sputum"])
        self.assertIn("người bạn vừa nhắc", turn["reply"])
        self.assertTrue(turn["urgent"])
        turn, _ = self.send("Hôm nay trời có mưa không?")
        self.assertEqual(turn["safety"]["self_flags"], ["blood_in_sputum"])
        self.assertEqual(turn["safety"]["other_person_flags"], [])
        database, agrees = sqlite_snapshot(web, self.client, self.database)
        self.assertTrue(agrees)
        self.assertEqual(database["safety_flags"], ["blood_in_sputum"])
        self.assertEqual(database["last_results"], [])

    def test_subject_boundary_in_compound_sentence(self):
        turn, _ = self.send("Me toi bi dau nguc trong khi toi bi sot.")
        self.assertEqual(turn["facts"].keys(), {"fever"})
        own = [item["code"] for item in turn["language_entities"]
               if item["experiencer"] == "other" and item["entity_type"] == "SYMPTOM"]
        self.assertEqual(own, ["chest_pain"])
        turn, _ = self.send("Tui ho và con tui ho ra máu.")
        self.assertEqual(turn["facts"].keys(), {"cough", "fever"})
        self.assertEqual(turn["safety"]["other_person_flags"], ["blood_in_sputum"])

    def test_general_cause_question_versus_current_risk(self):
        turn, _ = self.send("Ho ra máu có phải do thời tiết không?")
        self.assertFalse(turn["urgent"])
        self.assertFalse(turn["facts"])
        turn, _ = self.send("Tui ho ra máu, có phải do thời tiết?")
        self.assertTrue(turn["urgent"])
        self.assertIn("blood_in_sputum", turn["safety"]["self_flags"])

    def test_relative_alert_pauses_but_does_not_cancel_pending(self):
        intake, _ = self.send("Tui 30 tuổi, đau bụng quanh rốn.")
        question = intake["pending_question"]
        self.assertEqual(question["symptom"], "vomiting")
        relative, protocol = self.send("Bà tui ho ra máu.")
        self.assertEqual(protocol, "json")
        self.assertEqual(relative["pending_question"], question)
        ambiguous, _ = self.send("Đúng rồi.")
        self.assertNotIn("vomiting", ambiguous["facts"])
        self.send("Tui nói tiếp vụ đau bụng.")
        accepted, _ = self.send("Hông.")
        self.assertEqual(accepted["facts"]["vomiting"]["state"], "absent")

    def test_compound_time_has_one_scope_and_cannot_set_measurement(self):
        self.send("Tui choáng váng.")
        turn, _ = self.send("Luc dung 5 phut, tu hom qua.")
        self.assertEqual(turn["facts"]["dizziness"]["duration"], "tu hom qua")
        self.assertEqual(turn["facts"]["dizziness"]["circumstance"], "Luc dung 5 phut")
        self.assertIn("Luc dung 5 phut", self.client.get("/api/case").json["summary_text"])
        self.assertEqual(turn["facts"].keys(), {"dizziness"})

    def test_recovery_with_postposed_cues_without_assertion_checkpoint(self):
        with patch.object(assertion_model, "ROOT", self.database.parent):
            for symptom, active, incomplete, ended in (
                ("itching", "Da tui ngứa.", "Ngứa da thì đỡ rồi nhưng chưa hết.", "Ngứa da cũng đã hết rồi."),
                ("cough", "Tui đang ho.", "Ho cũng chưa hết hẳn đâu.", "Ho thì hết hẳn rồi."),
            ):
                with self.subTest(symptom=symptom):
                    self.client.post("/api/reset")
                    self.assertEqual(self.send(active)[0]["facts"][symptom]["state"], "present")
                    self.assertEqual(self.send(incomplete)[0]["facts"][symptom]["state"], "present")
                    self.assertEqual(self.send(ended)[0]["facts"][symptom]["state"], "resolved")


class OracleTests(unittest.TestCase):
    def test_novelty_is_not_semantic_evidence(self):
        expected = [{"id": "probe", "turns": [{"text": "x", "facts_count": 0, "new_reply": True}]}]
        record = {"id": "probe", "turn": 1, "text": "x", "answer": {"reply": "Chuyện khác nhé", "facts": {}, "results": []},
                  "saved": {"facts": {}, "followup": None, "urgent": False, "profile": {}}, "ms": 1}
        # The historical evaluator calculates percentile on two or more turns.
        expected[0]["turns"].append({"text": "y", "facts_count": 0, "new_reply": True})
        second = {**record, "turn": 2, "text": "y", "answer": {**record["answer"], "reply": "Mình đang nghe"}}
        report = evaluate(expected, [record, second])
        self.assertEqual((report["novelty_passed"], report["response_checked"]), (2, 0))
        rule = {"asks_about_cough": {"all": [["bạn còn ho", "bạn ho được bao lâu"]]}}
        self.assertFalse(response_checks(rule, second["answer"]["reply"])["asks_about_cough"])

    def test_catalogue_rejects_phantom_states_and_unseen_other(self):
        faulty = {"confirmed": [], "denied": ["fever"], "resolved": [], "unknown": ["fever"],
                  "mentions": [], "all_mentions": []}
        with patch("nlp.extract_symptoms_with_context", return_value=faulty):
            row = catalogue_row("Nếu bị sốt thì sao?", "fever", "hypothetical")
            self.assertFalse(row["passed"])
            self.assertEqual(len(row["unexpected_states"]), 2)
        with patch("nlp.extract_symptoms_with_context", return_value={}):
            self.assertFalse(catalogue_row("Má tui bị sốt.", "fever", "other")["passed"])


if __name__ == "__main__":
    unittest.main()
