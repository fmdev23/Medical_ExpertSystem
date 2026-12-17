"""Kiểm thử hành vi giao tiếp, dữ kiện theo thời gian và đối chiếu API của Closure."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app as web
from nlp import extract_symptoms_with_context
from scripts.evaluate_phase2_1_1 import grade, load_suite, observations
from test_app import unpack


class ClosureDialogueTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(prefix="yai-closure-"))
        database = str(Path(directory) / "session.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=database))
        self.enterContext(patch.dict("os.environ", CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                   DIAGNOSIS_MODEL="disabled"))
        self.addCleanup(web._store_cache.pop, database, None)
        self.client = web.app.test_client()

    def send(self, text):
        response = self.client.post("/api/chat", json={"message": text})
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def case(self):
        return self.client.get("/api/case").json

    def test_screenshot_messages_match_contract_across_all_twelve_turns(self):
        path = Path(__file__).resolve().parents[1] / "data" / "phase2_1_2_closure_screenshot.jsonl"
        cases, _ = load_suite(path)
        report = grade(cases, observations(cases, model="disabled"))
        self.assertEqual(report["turns"], 12)
        for row in report["records"]:
            with self.subTest(turn=row["turn"]):
                self.assertTrue(all(all(checks.values()) for checks in row["checks"].values()), row["checks"])
        final = report["records"][-1]["saved"]
        self.assertEqual(set(final["symptoms"]), {"Chóng mặt", "Đau họng", "Sốt cao", "Ho", "Đau bụng", "Buồn nôn"})
        self.assertEqual(final["followup"]["field"], "temperature_c")
        self.assertNotIn("age", final["profile"])
        self.assertNotIn("\nSốt: ", final["summary_text"])
        for turn in (8, 9):
            repeated_reply = report["records"][turn - 1]["answer"]["reply"]
            self.assertIn("vẫn ghi nhận đau họng", repeated_reply)
            self.assertNotIn("Khi nào cần khám", repeated_reply)

    def test_current_assessment_questions_use_session_and_leave_facts_untouched(self):
        self.send("Tui hắt hơi với sổ mũi.")
        facts = self.case()["facts"]
        for question in (
            "Vậy cuối cùng tôi bị gì?", "Rốt cuộc tôi bị gì?", "Thế cuối cùng là sao?",
            "Vậy tôi đang bị bệnh gì?", "Chốt lại tình trạng của tôi thế nào?",
            "Các triệu chứng này có thể là bệnh gì?", "Tôi có vấn đề gì vậy?", "Tui bị gì vậy?",
            "Roi rot cuoc tui bi sao", "Vậy là tui bị gì hả?", "Cuoi cung em bii gi",
        ):
            with self.subTest(question=question):
                reply = self.send(question)
                self.assertEqual(reply["conversation_intent"], "assessment")
                self.assertEqual(reply["facts"], facts)
                for symptom in ("hắt hơi", "sổ mũi"):
                    self.assertIn(symptom, reply["reply"].casefold())
                self.assertEqual(reply["results"], [])
        for question, expected in (
            ("Tôi muốn hỏi đau khi nuốt là bệnh gì.", "information"),
            ("Vậy có cần đi khám không?", "care"),
            ("Bạn ghi nhận được gì rồi?", "summary"),
            ("Cảm ơn bạn, thế là được rồi.", None),
            ("Tôi không biết bị gì nên muốn hỏi bạn một khái niệm", None),
        ):
            with self.subTest(question=question):
                reply = self.send(question)
                if expected:
                    self.assertEqual(reply["conversation_intent"], expected)
                else:
                    self.assertNotEqual(reply["conversation_intent"], "assessment")
                self.assertEqual(reply["facts"], facts)

    def test_assessment_tail_preserves_a_new_report_and_safety(self):
        self.send("Tui buồn nôn.")
        reported = self.send("Tui còn đau đầu, vậy cuối cùng tui bị gì?")
        self.assertEqual(reported["conversation_intent"], "assessment")
        self.assertEqual(set(reported["facts"]), {"headache", "nausea"})
        self.assertNotEqual(reported["processing"]["diagnosis"].get("provider"), "local_diagnosis_model")
        urgent = self.send("Tui ho ra máu, vậy tôi bị gì?")
        self.assertIn("blood_in_sputum", urgent["safety"]["self_flags"])
        self.assertEqual(self.send("Rốt cuộc tui bị sao?")["results"], [])
        self.assertTrue(self.case()["urgent"])

    def test_information_request_does_not_discard_a_separate_symptom_report(self):
        reply = self.send("Tui muốn hỏi chuyện sức khỏe. Mấy bữa nay tui ho khan.")
        self.assertEqual(reply["facts"]["cough"]["state"], "present")
        saved = self.case()["facts"]
        question = self.send("Nuốt nước miếng thấy rát là bệnh gì?")
        self.assertEqual(question["conversation_intent"], "information")
        self.assertEqual(question["facts"], saved)

    def test_unprompted_age_preference_keeps_clinical_scope_and_does_not_guess(self):
        self.assertEqual(self.send("Em chưa muốn nói tuổi ạ.")["primary_intent"], "unknown")
        self.assertNotIn("age", self.case()["profile"])
        self.send("Em đau đầu và hơi chóng mặt.")
        self.assertEqual(self.send("Em chưa muốn nói tuổi ạ.")["conversation_intent"], "age_preference")
        record = self.case()
        self.assertEqual(record["profile"]["age_unavailable"], "declined")
        self.assertNotIn("age", record["profile"])
        self.assertEqual(set(record["facts"]), {"headache", "dizziness"})

    def test_swallowing_pain_and_assertion_variants(self):
        for phrase in (
            "Đau khi nuốt", "Nuốt nước bọt bị đau", "Nuốt nước miếng đau", "Nuốt nước bọt thấy rát",
            "Nuốt đau cổ họng", "Họng đau khi nuốt", "Mỗi lần nuốt nước bọt là đau",
            "Nuot nuoc bot bi dau", "Nuot nuoc mieng thay rat",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(extract_symptoms_with_context(phrase)["confirmed"], ["sore_throat"])
        for phrase, state in (
            ("Tôi không đau khi nuốt.", "denied"), ("Nuốt nước bọt không đau.", "denied"),
            ("Trước đây nuốt nước bọt bị đau nhưng giờ hết rồi.", "resolved"),
        ):
            with self.subTest(phrase=phrase):
                parsed = extract_symptoms_with_context(phrase)
                self.assertFalse(parsed["confirmed"])
                self.assertEqual(parsed[state], ["sore_throat"])
        for phrase in ("Nếu nuốt nước bọt bị đau thì sao?", "Bạn tôi nuốt nước bọt bị đau.",
                       "Tôi nuốt khó.", "Tui nuốt bị vướng.", "Đau cổ sau khi tập thể dục"):
            with self.subTest(phrase=phrase):
                self.assertNotIn("sore_throat", extract_symptoms_with_context(phrase)["confirmed"])
        for phrase in ("Nuốt bị vướng.", "Nuốt khó."):
            with self.subTest(phrase=phrase):
                self.assertIn("khó trôi", self.send(phrase)["reply"])
                facts = self.case()["facts"]
                self.assertEqual(set(facts), {"difficulty_swallowing"})
                self.assertEqual(facts["difficulty_swallowing"]["state"], "present")

    def test_fevers_keep_distinct_internal_levels_and_one_tag(self):
        simple = self.send("Tôi bị sốt.")
        self.assertEqual(simple["symptoms"], ["Sốt"])
        high = self.send("Tôi bị sốt cao và ho khan.")
        self.assertEqual(set(high["facts"]), {"fever", "high_fever", "cough"})
        self.assertEqual(set(high["symptoms"]), {"Sốt cao", "Ho"})
        self.assertEqual(high["facts"]["fever"]["implied_by"], "high_fever")
        ended = self.send("Tôi đã hết sốt cao.")
        self.assertEqual(ended["facts"]["fever"]["state"], "resolved")
        self.assertEqual(ended["resolved"], ["Sốt cao"])
        self.assertEqual(ended["symptoms"], ["Ho"])
        recurrent = self.send("Tôi lại bị sốt.")
        self.assertEqual(recurrent["facts"]["fever"]["state"], "present")
        self.assertEqual(recurrent["facts"]["high_fever"]["state"], "resolved")
        self.assertEqual(set(recurrent["symptoms"]), {"Sốt", "Ho"})
        for phrase in ("Nếu bị sốt cao thì sao?", "Má tui bị sốt cao."):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.send(phrase)["facts"], recurrent["facts"])

    def test_fevers_are_updated_by_order_and_specific_negation(self):
        ended = self.send("Tôi bị sốt cao, sau đó đã hết sốt.")
        self.assertEqual(set(ended["symptoms"]), set())
        self.assertEqual(ended["resolved"], ["Sốt cao"])
        renewed = self.send("Tôi hết sốt rồi nhưng giờ lại sốt cao.")
        self.assertEqual(renewed["symptoms"], ["Sốt cao"])
        reduced = self.send("Tôi sốt nhẹ, không phải sốt cao.")
        self.assertEqual(reduced["symptoms"], ["Sốt"])
        self.assertEqual(reduced["denied"], ["Sốt cao"])
        self.send("Tôi sốt cao và ho.")
        still_coughing = self.send("Tôi hết sốt rồi nhưng vẫn còn ho.")
        self.assertEqual(still_coughing["symptoms"], ["Ho"])
        self.assertEqual(still_coughing["resolved"], ["Sốt cao"])
        specific = self.send("Tôi không bị sốt cao.")
        self.assertEqual(specific["denied"], ["Sốt cao"])
        self.assertNotIn("Sốt", specific["denied"])

    def test_older_implied_fever_record_still_closes_the_linked_parent(self):
        self.send("Tui sốt cao.")
        with self.client.session_transaction() as session:
            session_id = session["sid"]
        store = web.get_store()
        record = store.load(session_id)
        record["facts"]["fever"].pop("implied_by")
        store.save(session_id, record)
        ended = self.send("Giờ tui hết sốt cao rồi.")
        self.assertFalse(ended["symptoms"])
        self.assertEqual(ended["resolved"], ["Sốt cao"])

    def test_explicit_resume_and_polite_greeting_do_not_overwrite_medical_facts(self):
        self.assertEqual(self.send("Dạ, xin chào bạn.")["conversation_intent"], "greeting")
        self.send("Tui buồn quá.")
        self.send("Sáng mới ngủ dậy tui thấy hơi choáng.")
        clinical = self.case()
        self.assertEqual(clinical["facts"]["dizziness"]["circumstance"], "ngủ dậy")
        self.assertEqual(self.send("Quay lại chuyện tâm sự.")["primary_intent"], "emotional_support")
        referent = self.send("Có.")
        self.assertEqual(referent["facts"], clinical["facts"])
        resumed = self.send("Quay lại vụ chóng mặt.")
        self.assertEqual(resumed["conversation_intent"], "resume")
        self.assertEqual(resumed["facts"], clinical["facts"])

    def test_indirect_emotion_is_not_a_physical_complaint(self):
        for text in ("Dạo này tui khó mở lòng với ai.", "Mấy nay mình thấy lòng nặng trĩu."):
            with self.subTest(text=text):
                reply = self.send(text)
                self.assertEqual(reply["primary_intent"], "emotional_support")
                self.assertEqual(reply["facts"], {})
        urgent = self.send("Em thấy lòng nặng trĩu, nhưng cũng tức ngực và khó thở.")
        self.assertEqual(urgent["safety"]["self_flags"], ["chest_pain_with_breathing_difficulty"])

    def test_episode_timing_does_not_replace_onset_or_borrow_another_fact(self):
        self.send("Tui đau bụng.")
        first = self.send("Tối qua có một lần, sáng nay lại bị.")
        self.assertEqual(first["facts"]["abdominal_pain"]["prior_episode"], "Tối qua")
        self.assertEqual(first["facts"]["abdominal_pain"]["recurrence"], "sáng nay")
        food = self.send("Trước khi ăn thì bình thường, ăn xong mới thấy đau.")
        self.assertEqual(food["facts"]["abdominal_pain"]["circumstance"], "sau khi ăn")
        self.assertNotIn("duration", food["facts"]["abdominal_pain"])
        earlier = self.send("Tui còn bị đau đầu.")["facts"]
        self.assertEqual(self.send("Tối qua có một lần, sáng nay lại bị.")["facts"], earlier)


if __name__ == "__main__":
    unittest.main()
