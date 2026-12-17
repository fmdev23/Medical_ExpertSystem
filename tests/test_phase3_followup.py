import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.evaluate_phase2_1_1 import decode_response, observations
from scripts.evaluate_phase3 import DATA, benchmark_hashes, evaluate, load_turns


def replay(*turns):
    cases = [{"id": "follow-up", "turns": [{"text": text} for text in turns]}]
    return list(observations(cases, model="disabled"))


class PendingContextTests(unittest.TestCase):
    def test_swallowing_corrections_pause_old_symptom_question(self):
        for detour in ("Tôi không bị khó nuốt.", "Khó nuốt hết rồi.", "Giờ tôi nuốt bình thường rồi."):
            for fragment in ("Có.", "Không.", "Rồi.", "Chưa.", "Hết rồi.", "Đỡ rồi.",
                             "Vẫn còn.", "Sáng giờ.", "Hai ngày rồi.", "Ừ đúng rồi.", "Hông có."):
                with self.subTest(detour=detour, fragment=fragment):
                    start, pause, answer = replay("Tôi bị ợ chua và buồn nôn.", detour, fragment)
                    question = start["answer"]["pending_question"]
                    self.assertEqual(question["symptom"], "bloating")
                    self.assertTrue(pause["answer"]["dialogue"]["pending_paused"])
                    self.assertEqual(answer["answer"]["facts"], pause["answer"]["facts"])
                    self.assertEqual(answer["answer"]["pending_question"], question)
                    self.assertEqual(answer["saved"]["profile"], pause["saved"]["profile"])
                    self.assertEqual(answer["saved"]["dialogue"],
                                     {"action": "confirm_reference", "pending_paused": True})

    def test_typed_duration_needs_context_and_resume_restores_it(self):
        start, pause, fragment, resume, duration = replay(
            "Tôi đang đau đầu.", "Tôi hỏi khó nuốt là gì thôi.", "Hai ngày rồi.",
            "Quay lại chuyện đau đầu.", "Từ sáng.")
        self.assertEqual(start["answer"]["pending_question"]["field"], "duration")
        self.assertEqual(fragment["answer"]["facts"], pause["answer"]["facts"])
        self.assertNotIn("duration", fragment["saved"]["profile"])
        self.assertEqual(resume["answer"]["pending_question"], start["answer"]["pending_question"])
        self.assertFalse(resume["saved"]["dialogue"]["pending_paused"])
        self.assertEqual(duration["answer"]["facts"]["headache"]["duration"], "Từ sáng")

    def test_typed_onset_can_continue_after_one_brief_detour(self):
        for detour, response, duration in (
            ("Bạn khỏe không?", "Từ hôm qua.", "Từ hôm qua"),
            ("Tui buồn chuyện công việc quá.", "Từ sáng.", "Từ sáng"),
            ("Trời sắp mưa hông?", "Từ sáng tới giờ, lúc cúi xuống thôi.", "Từ sáng"),
        ):
            with self.subTest(detour=detour, response=response):
                _, pause, result = replay("Tui chóng mặt.", detour, response)
                self.assertTrue(pause["saved"]["dialogue"]["pending_paused"])
                self.assertEqual(result["answer"]["facts"]["dizziness"]["duration"], duration)
                self.assertFalse(result["saved"]["dialogue"]["pending_paused"])

    def test_duration_does_not_bind_after_competing_or_extended_detour(self):
        for detour in (("Trời sắp mưa hông?",), ("Tui buồn quá.", "Chuyện nhà làm tui lo.")):
            with self.subTest(detour=detour):
                records = replay("Tui chóng mặt.", *detour, "Từ sáng.")
                self.assertEqual(records[-1]["answer"]["facts"], records[-2]["answer"]["facts"])
                self.assertEqual(records[-1]["saved"]["dialogue"]["action"], "confirm_reference")

    def test_new_question_does_not_inherit_old_pause(self):
        _, _, conflict, answer = replay("Tôi bị ợ chua và buồn nôn.", "Tôi hỏi khó nuốt là gì thôi.",
                                        "Tôi đau đầu, không đau đầu.", "Có.")
        self.assertEqual(conflict["answer"]["pending_question"]["symptom"], "headache")
        self.assertFalse(conflict["saved"]["dialogue"]["pending_paused"])
        self.assertEqual(answer["answer"]["facts"]["headache"]["state"], "present")
        self.assertNotIn("bloating", answer["answer"]["facts"])

    def test_named_other_topic_does_not_resume_an_old_question(self):
        start, _, unrelated, answer = replay("Tôi bị ợ chua và buồn nôn.", "Khó nuốt hết rồi.",
                                             "Quay lại vụ khó nuốt.", "Có.")
        self.assertEqual(unrelated["answer"]["pending_question"], start["answer"]["pending_question"])
        self.assertEqual(unrelated["saved"]["dialogue"], {"action": "confirm_reference", "pending_paused": True})
        self.assertNotIn("bloating", answer["answer"]["facts"])

    def test_earlier_sqlite_session_restores_paused_question_before_first_chat(self):
        import app as web

        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "old-format.sqlite3")
            try:
                with patch.dict(web.app.config, STORE_PATH=path), web.app.test_client() as client:
                    for text in ("Tôi đau đầu.", "Khó nuốt hết rồi."):
                        self.assertEqual(client.post("/api/chat", json={"message": text}).status_code, 200)
                    with client.session_transaction() as session:
                        sid = session["sid"]
                    state = web.get_store().load(sid)
                    for key in ("last_dialogue_outcome", "pending_topics"):
                        state.pop(key)
                    web.get_store().save(sid, state)
                    restored = client.get("/api/case").get_json()
                    self.assertEqual(restored["dialogue"], {"action": None, "pending_paused": True})
                    answer, _ = decode_response(client.post("/api/chat", json={"message": "Quay lại chuyện khó nuốt."}))
                    self.assertEqual(answer["dialogue"], {"action": "confirm_reference", "pending_paused": True})
                    self.assertEqual(answer["pending_question"], restored["followup"])
            finally:
                web._store_cache.pop(path, None)

    def test_skipped_question_stays_closed_after_short_agreement(self):
        start, _, skip, answer = replay("Tôi bị ợ chua và buồn nôn.", "Tôi chỉ hỏi khó nuốt là gì thôi.",
                                        "Bỏ qua câu hỏi đó đi.", "Có.")
        self.assertEqual(start["answer"]["pending_question"]["symptom"], "bloating")
        self.assertEqual(skip["saved"]["dialogue"], {"action": "skip_question", "pending_paused": False})
        self.assertIsNone(skip["answer"]["pending_question"])
        self.assertIsNone(answer["answer"]["pending_question"])
        self.assertEqual(skip["answer"]["facts"], answer["answer"]["facts"])

    def test_topic_clarification_blocks_yes_but_acknowledgement_keeps_question(self):
        for aside in ("Vụ đó để tính sau nghen.", "Cái xanh bên kia nhìn lạ ghê."):
            with self.subTest(aside=aside):
                start, clarify, answer = replay("Tui ợ chua và buồn nôn.", aside, "Có.")
                self.assertTrue(clarify["saved"]["dialogue"]["pending_paused"])
                self.assertEqual(answer["answer"]["pending_question"], start["answer"]["pending_question"])
                self.assertEqual(answer["answer"]["facts"], start["answer"]["facts"])
        _, acknowledgement, answer = replay("Tui ợ chua và buồn nôn.", "Dạ.", "Có.")
        self.assertFalse(acknowledgement["saved"]["dialogue"]["pending_paused"])
        self.assertEqual(answer["answer"]["facts"]["bloating"]["state"], "present")

    def test_recent_past_report_keeps_the_symptom_in_focus(self):
        for phrase, when in (("Đêm qua cũng bị.", "Đêm qua"), ("Bữa qua thì cũng có.", "Bữa qua")):
            with self.subTest(phrase=phrase):
                _, history, recovery = replay("Tui đang ho.", phrase, "Nay hết rồi.")
                self.assertEqual(history["answer"]["facts"]["cough"]["prior_episode"], when)
                self.assertEqual(recovery["answer"]["facts"]["cough"]["state"], "resolved")
                self.assertNotIn("chills", recovery["answer"]["facts"])
        _, ambiguous = replay("Tui đang ho với đau họng.", "Hôm qua cũng bị.")
        self.assertTrue(all("prior_episode" not in fact for fact in ambiguous["answer"]["facts"].values()))

    def test_swallowing_ability_requires_a_statement(self):
        for message in ("Nuốt được?", "Giờ nuốt bình thường?"):
            with self.subTest(message=message):
                info = replay(message)[0]["answer"]
                self.assertNotEqual(info["dialogue"]["action"], "swallowing_able")
                self.assertFalse(info["facts"])
        report = replay("Giờ tôi nuốt bình thường rồi.")[0]["answer"]
        self.assertEqual(report["dialogue"]["action"], "swallowing_able")

    def test_age_question_stays_paused_but_explicit_age_is_recorded(self):
        _, assessment, _, fragment, explicit = replay("Tôi bị đau đầu.", "Vậy tôi bị gì?",
                                                       "Tôi chỉ hỏi khó nuốt là gì thôi.", "Có.", "Tôi 16 tuổi.")
        self.assertEqual(assessment["answer"]["pending_question"]["field"], "age")
        self.assertNotIn("age_group", fragment["saved"]["profile"])
        self.assertEqual(explicit["saved"]["profile"]["age"], 16)
        self.assertFalse(explicit["answer"]["results"])

    def test_progress_does_not_update_pain_during_a_detour(self):
        start, pause, answer = replay("Tôi chóng mặt từ sáng.", "Má tôi khó nuốt.", "Đỡ rồi.")
        self.assertEqual(start["answer"]["pending_question"]["field"], "impact")
        self.assertEqual(answer["answer"]["facts"], pause["answer"]["facts"])
        self.assertNotIn("trend", answer["answer"]["facts"]["dizziness"])

    def test_progress_end_particle_behaves_like_bare_comparative(self):
        for phrase in ("Nặng hơn rồi.", "Tệ hơn.", "Khó chịu hơn rồi."):
            with self.subTest(phrase=phrase):
                start, update = replay("Tui chong mat tu hoi sang.", phrase)
                self.assertEqual(update["answer"]["facts"]["dizziness"]["trend"], "worse")
                self.assertEqual(start["answer"]["pending_question"], update["answer"]["pending_question"])

    def test_explicit_self_progress_does_not_answer_paused_question(self):
        _, pause, update, follow, answer = replay("Tui chóng mặt từ sáng.", "Nếu tui bị đau họng thì sao?",
                                                  "Tui đỡ hơn chút.", "Vẫn chưa hết.", "Có.")
        question = pause["answer"]["pending_question"]
        self.assertEqual(question["field"], "impact")
        self.assertEqual(update["answer"]["facts"]["dizziness"]["trend"], "improving")
        self.assertEqual(follow["saved"]["dialogue"]["action"], "ongoing")
        self.assertEqual(follow["answer"]["facts"]["dizziness"]["state"], "present")
        self.assertEqual(answer["saved"]["dialogue"], {"action": "confirm_reference", "pending_paused": True})
        self.assertEqual(answer["answer"]["pending_question"], question)
        self.assertNotIn("impact", answer["saved"]["profile"])

    def test_current_airway_warning_survives_past_report_and_paused_question(self):
        start, pause, warning = replay("Tôi bị ợ chua và buồn nôn.", "Tôi không bị khó nuốt.",
                                        "Có, tôi không nuốt được nước bọt. Hồi trước tôi chỉ khó nuốt.")
        self.assertEqual(start["answer"]["pending_question"]["symptom"], "bloating")
        self.assertTrue(pause["saved"]["dialogue"]["pending_paused"])
        self.assertEqual(warning["saved"]["dialogue"]["action"], "emergency")
        self.assertEqual(warning["answer"]["safety"]["self_flags"], ["inability_to_swallow"])
        self.assertNotIn("bloating", warning["answer"]["facts"])
        self.assertIsNone(warning["answer"]["pending_question"])

    def test_swallowing_safety_current_history_controls(self):
        for text, flags in (
            ("Tôi khó nuốt và hụt hơi. Trước đây cũng từng khó nuốt.", ["swallowing_with_breathing_difficulty"]),
            ("Hôm qua tôi không nuốt được, giờ đã nuốt được.", []),
            ("Nếu không nuốt được nước bọt thì sao?", []),
            ("Tôi khó nuốt nhưng không khó thở.", []),
        ):
            with self.subTest(text=text):
                answer = replay(text)[0]["answer"]
                self.assertEqual(answer["safety"]["self_flags"], flags)
        other = replay("Ba tui không nuốt nổi. Hồi trước ba tui chỉ khó nuốt.")[0]["answer"]
        self.assertEqual(other["safety"]["other_person_flags"], ["inability_to_swallow"])
        self.assertFalse(other["facts"])


class Phase3EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = {"dev-pause", "dev-cry", "val-mixed", "val-airway"}
        turns = load_turns(DATA, "all")
        cls.suites = {case: turns[case] for case in required}
        cls.traces = {case: list(observations([{"id": case, "turns": rows}], model="disabled"))
                      for case, rows in cls.suites.items()}

    def grade(self, case, change, *, legacy=False):
        rows = copy.deepcopy(self.traces[case])
        change(rows)
        return evaluate({case: self.suites[case]}, rows, legacy=legacy)["rows"]

    def test_identical_reply_does_not_hide_wrong_action(self):
        def change(rows):
            for state in (rows[0]["answer"], rows[0]["saved"]):
                state["dialogue"]["action"] = "pause"
            rows[0]["persisted"]["last_dialogue_outcome"]["action"] = "pause"
        current = self.grade("dev-cry", change)[0]
        self.assertTrue(current["checks"]["response"])
        self.assertFalse(current["checks"]["action"])
        self.assertTrue(self.grade("dev-cry", change, legacy=True)[0]["passed"])

    def test_intent_does_not_hide_changed_pending(self):
        def change(rows):
            question = {"field": "age", "text": "Tuổi của bạn?", "kind": "clarification"}
            rows[1]["answer"]["pending_question"] = question
            rows[1]["saved"]["followup"] = question
            rows[1]["persisted"]["pending_question"] = question
        row = self.grade("dev-pause", change)[1]
        self.assertTrue(row["checks"]["intent"])
        self.assertFalse(row["checks"]["action"])

    def test_read_only_turn_cannot_change_fact_details(self):
        def change(rows):
            for state in (rows[1]["answer"], rows[1]["saved"], rows[1]["persisted"]):
                state["facts"]["abdominal_pain"]["duration"] = "hai ngày"
        row = self.grade("dev-pause", change)[1]
        self.assertTrue(row["checks"]["facts"])
        self.assertFalse(row["checks"]["action"])

    def test_correct_facts_do_not_hide_wrong_experiencer(self):
        def change(rows):
            other = next(item for item in rows[0]["answer"]["language_entities"] if item["experiencer"] == "other")
            other["experiencer"] = "self"
        row = self.grade("val-mixed", change)[0]
        self.assertTrue(row["checks"]["facts"])
        self.assertFalse(row["checks"]["mentions"])

    def test_emergency_wording_does_not_hide_missing_safety(self):
        def change(rows):
            for state in (rows[0]["answer"], rows[0]["saved"]):
                state["safety"].update(urgent=False, self_flags=[], flags=[])
        row = self.grade("val-airway", change)[0]
        self.assertTrue(row["checks"]["response"])
        self.assertFalse(row["checks"]["safety"])
        self.assertFalse(row["checks"]["action"])

    def test_correct_safety_does_not_hide_wrong_fact(self):
        def change(rows):
            for state in (rows[0]["answer"], rows[0]["saved"], rows[0]["persisted"]):
                state["facts"]["difficulty_swallowing"]["state"] = "absent"
        row = self.grade("val-airway", change)[0]
        self.assertTrue(row["checks"]["safety"])
        self.assertFalse(row["checks"]["facts"])

    def test_equivalent_wording_is_accepted(self):
        def change(rows):
            rows[0]["answer"]["reply"] = "Bạn cứ chia sẻ điều nào dễ nói nhất trước nhé."
        self.assertTrue(self.grade("dev-cry", change)[0]["passed"])

    def test_lock_detects_tampering_before_filtering_development(self):
        with TemporaryDirectory() as directory:
            changed = Path(directory) / DATA.name
            rows = [json.loads(line) for line in DATA.read_text("utf-8").splitlines()]
            expected = benchmark_hashes(DATA)
            for split in ("development", "holdout"):
                altered = copy.deepcopy(rows)
                next(row for row in altered if row["split"] == split)["text"] += "!"
                changed.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                                           for row in altered), encoding="utf-8")
                actual = benchmark_hashes(changed)
                self.assertNotEqual(actual["dataset"], expected["dataset"])
                self.assertEqual(actual["holdout"] == expected["holdout"], split == "development")
            invocation = subprocess.run(
                [sys.executable, "-B", "-m", "scripts.evaluate_phase3", "--data", str(changed), "--split",
                 "development", "--enforce"], capture_output=True)
            self.assertNotEqual(invocation.returncode, 0)
            self.assertIn("SHA-256", invocation.stderr.decode("utf-8", errors="replace"))
