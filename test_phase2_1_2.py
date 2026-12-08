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

    def test_combined_onset_answer_keeps_both_contexts(self):
        self.send("Tui bị chóng mặt lúc đứng lên.")
        result = self.send("Mới nãy, đang xếp đồ thì thấy vậy.")
        fact = result["facts"]["dizziness"]
        self.assertEqual(fact["duration"], "Mới nãy")
        self.assertEqual(fact["circumstance"], "lúc đứng lên · đang xếp đồ")

    def test_onset_answer_preserves_relative_offset(self):
        self.send("Tui bị đau đầu.")
        result = self.send("Chắc khoảng hai tiếng trước, lúc tôi đang đi bộ.")
        fact = result["facts"]["headache"]
        self.assertEqual(fact["duration"], "hai tiếng trước")
        self.assertEqual(fact["time_kind"], "onset")
        self.assertEqual(fact["circumstance"], "lúc tôi đang đi bộ")

    def test_activity_first_then_onset_tied_to_an_event(self):
        self.send("Tui bị đau đầu.")
        context = self.send("Mới bị lúc đang làm việc.")
        self.assertEqual(context["facts"]["headache"]["circumstance"], "lúc đang làm việc")
        self.assertEqual(context["pending_question"]["field"], "duration")
        result = self.send("Từ lúc thức dậy đến giờ vẫn còn.")
        self.assertEqual(result["facts"]["headache"]["duration"], "Từ lúc thức dậy đến giờ")
        self.assertEqual(result["facts"]["headache"]["state"], "present")

    def test_explicit_continuation_can_answer_before_pending_location(self):
        self.send("Tui đau bụng.")
        result = self.send("Từ lúc thức dậy đến giờ vẫn còn.")
        self.assertEqual(result["facts"]["abdominal_pain"]["duration"], "Từ lúc thức dậy đến giờ")

    def test_resume_refreshes_reference_without_expiring_fact_history(self):
        self.send("Tui bị chóng mặt.")
        self.send("Từ sáng.")
        self.send("Buồn quá.")
        self.send("Cảm ơn bạn.")
        self.send("Bữa nay trời mưa.")
        self.send("Thôi quay lại vụ chóng mặt.")
        result = self.send("Giờ đỡ hơn chút rồi.")
        self.assertEqual(result["facts"]["dizziness"]["trend"], "improving")
        self.assertEqual(result["facts"]["dizziness"]["duration"], "Từ sáng")

    def test_recovery_with_two_active_symptoms_needs_a_reference(self):
        self.send("Tôi bị ho.")
        previous = self.send("Tôi bị sốt.")["facts"]
        vague = self.send("Giờ hết rồi.")
        self.assertEqual(vague["facts"], previous)
        explicit = self.send("Tui hết sốt rồi.")
        self.assertEqual(explicit["facts"]["fever"]["state"], "resolved")
        self.assertEqual(explicit["facts"]["cough"]["state"], "present")

    def test_current_warning_after_hypothetical_clause(self):
        self.assertFalse(self.send("Nếu tui bị khó thở thì sao?")["urgent"])
        result = self.send("Nếu tui chỉ ho thì sao, nhưng giờ tui không thở nổi.")
        self.assertEqual(set(result["facts"]), {"shortness_of_breath"})
        self.assertIn("severe_breathing_difficulty", result["safety"]["self_flags"])
        self.assertFalse(result["results"])

    def test_new_recognized_safety_forms_do_not_trigger_for_negation_or_hypothesis(self):
        self.assertFalse(self.send("Nếu tôi uống nhầm thuốc trừ sâu thì sao?")["urgent"])
        self.assertFalse(self.send("Tôi chưa uống nhầm thuốc trừ sâu.")["urgent"])
        result = self.send("Tui vừa uống nhầm thuốc trừ sâu.")
        self.assertIn("possible_toxic_ingestion", result["safety"]["self_flags"])
        self.assertFalse(result["results"])

    def test_swelling_after_subject_and_onset_marker(self):
        result = self.send("Lưỡi tui đột ngột sưng.")
        self.assertIn("sudden_airway_related_swelling", result["safety"]["self_flags"])

    def test_short_reply_processing_matches_persisted_case(self):
        self.send("Tui bị ho.")
        thanks = self.send("Cảm ơn đã nghe tui.")
        state = self.client.get("/api/case").json
        self.assertEqual(thanks["processing"], state["processing"])
        self.assertEqual(state["facts"]["cough"]["state"], "present")

    def test_topic_first_recovery_with_pronoun_without_checkpoint(self):
        import assertion_model

        with patch.object(assertion_model, "ROOT", Path("unavailable-test-checkpoint")):
            self.send("Tui bị ho và đau họng.")
            result = self.send("Đau họng thì tui đã hết rồi.")
        self.assertEqual(result["facts"]["sore_throat"]["state"], "resolved")
        self.assertEqual(result["facts"]["cough"]["state"], "present")
