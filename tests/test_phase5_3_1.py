"""Tách đề xuất cloud, câu hỏi theo ngữ cảnh và dữ kiện lưu thật."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

import providers
from cloud_api import ApiReply
from scripts.evaluate_phase5_3_1 import seed_case
from semantic_cloud import decode_contextual_turn
from test_app import unpack, web


EMPTY_ANSWER = {"question_id": "", "field": "", "evidence": "", "value": ""}


def completion(*, answer=EMPTY_ANSWER, unmapped=()):
    data = {"intent": "medical_symptom" if unmapped else "clarification", "subject": "self", "facts": [],
            "slots": [], "answer": answer, "unmapped": list(unmapped)}
    return ApiReply(200, 22, {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]})


class ContextHardeningTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(prefix="yai-p531-"))
        self.db = str(Path(folder) / "case.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=self.db))
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="semantic", ALLOW_CLOUD_CHAT="true", DIAGNOSIS_MODEL="disabled",
                                     GROQ_MODEL="openai/gpt-oss-20b", GROQ_BASE_URL="https://api.groq.com/openai/v1",
                                     GROQ_API_KEY="qa-placeholder", YAI_TRACE_TURNS="1"))
        self.enterContext(patch.dict(providers._failures, {}, clear=True))
        self.addCleanup(web._store_cache.pop, self.db, None)
        self.client = web.app.test_client()

    def chat(self, text, consent=True):
        response = self.client.post("/api/chat", json={"message": text, "cloud_consent": consent})
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def snapshot(self):
        with self.client.session_transaction() as browser:
            sid = browser["sid"]
        return web.get_store().load(sid)

    def test_cloud_answer_uses_exact_question_and_writes_one_typed_detail(self):
        opening = self.chat("Tui đau đầu hai bên thái dương.", consent=False)
        self.assertEqual(opening["pending_question"]["field"], "duration")
        original = self.snapshot()["question_context"]
        self.client.get("/api/case")
        self.assertEqual(self.snapshot()["question_context"], original)

        def model(provider, path, token, *, body, **kwargs):
            self.assertEqual((provider, path), ("groq", "/chat/completions"))
            context = json.loads(body["messages"][1]["content"])
            self.assertEqual(context["pending"], {"id": original["id"], "field": "onset", "target_symptom": "headache"})
            self.assertNotIn("messages", context)
            self.assertNotIn("thái dương", body["messages"][1]["content"])
            return completion(answer={"question_id": original["id"], "field": "onset",
                                      "evidence": "Nhớ ra rồi, từ sáng.", "value": "từ sáng"})

        with patch("semantic_cloud.api_request", side_effect=model) as call:
            result = self.chat("Nhớ ra rồi, từ sáng.")
        call.assert_called_once()
        self.assertEqual(result["facts"]["headache"]["duration"], "từ sáng")
        self.assertEqual(result["facts"]["headache"]["slot_evidence"]["duration"]["turn"], 2)
        self.assertEqual(self.snapshot()["last_question"]["status"], "answered")
        self.assertEqual(self.snapshot()["last_question"]["id"], original["id"])
        context = result["processing"]["trace"]["steps"]["CONTEXT_RESOLUTION"]
        self.assertEqual(context["source"], "semantic")
        self.assertEqual(context["semantic_use"], "validated_pending_answer")
        self.assertEqual(result["processing"], self.client.get("/api/case").json["processing"])

    def test_cloud_agreement_is_distinct_from_a_cloud_assisted_write(self):
        seed_case(self.client, {"code": "headache", "field": "duration", "text": "Đau bắt đầu từ khi nào?"})
        answer = {"question_id": "q2", "field": "onset", "value": "Mới bị đây", "evidence": "Mới bị đây."}
        with patch("semantic_cloud.api_request", return_value=completion(answer=answer)):
            result = self.chat("Mới bị đây.")
        context = result["processing"]["trace"]["steps"]["CONTEXT_RESOLUTION"]
        self.assertEqual((context["source"], context["semantic_use"]), ("local", "agrees_with_local_answer"))
        self.assertEqual(result["facts"]["headache"]["duration"], "Mới bị đây")

    def test_time_volunteered_during_presence_question_preserves_question_scope(self):
        original = seed_case(self.client, {"code": "fever", "field": "presence", "prior": "cough",
                                           "text": "Bạn có sốt không?"})
        result = self.chat("Khoảng hai ngày rồi.", consent=False)
        self.assertEqual(result["facts"]["cough"]["duration"], "hai ngày")
        self.assertNotIn("fever", result["facts"])
        self.assertEqual(result["pending_question"], original)
        self.assertEqual(self.snapshot()["question_context"]["id"], "q2")

    def test_volunteered_continued_onset_does_not_answer_a_location_question(self):
        opening = self.chat("Mấy bữa nay tui nhức đầu nhẹ.", consent=False)
        self.assertEqual(opening["pending_question"]["field"], "headache_side")
        result = self.chat("Từ tối qua đến giờ.", consent=False)
        self.assertEqual(result["facts"]["headache"]["duration"], "Từ tối qua")
        self.assertNotIn("location", result["facts"]["headache"])
        self.assertEqual(result["pending_question"], opening["pending_question"])

    def test_impact_duration_does_not_supply_onset_for_an_unrelated_symptom(self):
        self.chat("Mũi tui nghẹt.", consent=False)
        result = self.chat("Vài ngày nay ngủ không yên.", consent=False)
        self.assertNotIn("duration", result["facts"]["runny_nose"])
        self.assertEqual(self.snapshot()["profile"]["impact_duration"], "Vài ngày nay")

    def test_stale_wrong_type_and_negated_cloud_answers_do_not_write(self):
        question = {"code": "headache", "field": "duration", "text": "Đau bắt đầu từ khi nào?"}
        samples = (("q8", "onset", "Nhớ ra rồi, từ sáng."), ("q2", "frequency", "Nhớ ra rồi, từ sáng."),
                   ("q2", "onset", "Không phải từ sáng."))
        for question_id, field, text in samples:
            with self.subTest(question_id=question_id, field=field, text=text):
                self.client = web.app.test_client()
                original = seed_case(self.client, question)
                answer = {"question_id": question_id, "field": field, "value": "từ sáng", "evidence": "từ sáng"}
                with patch("semantic_cloud.api_request", return_value=completion(answer=answer)):
                    result = self.chat(text)
                self.assertNotIn("duration", result["facts"]["headache"])
                self.assertEqual(result["pending_question"], original)

    def test_narrow_value_cannot_bypass_negative_or_competing_context(self):
        question = {"code": "headache", "field": "duration", "text": "Đau bắt đầu từ khi nào?"}
        for text in ("Không phải từ sáng.", "Nhớ ra rồi, từ sáng hay từ trưa thì không chắc."):
            with self.subTest(text=text):
                self.client = web.app.test_client()
                original = seed_case(self.client, question)
                answer = {"question_id": "q2", "field": "onset", "value": "từ sáng", "evidence": text}
                with patch("semantic_cloud.api_request", return_value=completion(answer=answer)):
                    result = self.chat(text)
                self.assertNotIn("duration", result["facts"]["headache"])
                self.assertEqual(result["pending_question"], original)
                self.assertIn("thông tin đang hỏi", result["reply"])

    def test_question_scope_does_not_inherit_new_symptom_after_pause(self):
        opened = self.chat("Tui đau đầu.", consent=False)
        self.chat("Hôm nay tui buồn quá.", consent=False)
        with patch("semantic_cloud.api_request", return_value=completion()) as api:
            result = self.chat("Mới bị đây.")
        self.assertNotIn("pending", json.loads(api.call_args.kwargs["body"]["messages"][1]["content"]))
        self.assertEqual(result["pending_question"], opened["pending_question"])
        self.assertNotIn("duration", result["facts"]["headache"])
        self.assertEqual(self.snapshot()["question_context"]["status"], "paused")

    def test_unmapped_current_evidence_is_a_candidate_not_a_fact(self):
        phrase = "Trong người có cảm giác như bị rung từ bên trong"
        with patch("semantic_cloud.api_request", return_value=completion(unmapped=[phrase])):
            result = self.chat(phrase + ".")
        self.assertFalse(result["facts"] or result["results"])
        self.assertEqual(self.snapshot()["unmapped_candidate"]["evidence"], phrase)
        self.assertIn("Mô tả cần làm rõ", self.client.get("/api/case").json["summary_text"])
        self.assertIn("chỗ nào", result["reply"])

    def test_partial_schema_validation_retains_unrelated_and_drops_conflict(self):
        def fact(code, state, evidence):
            return {"code": code, "state": state, "subject": "self", "evidence": evidence}

        phrase = "Tui ho. Tui sốt. Hổng có sốt."
        data = {"intent": "medical_symptom", "subject": "self", "facts": [fact("cough", "present", "Tui ho"),
                fact("fever", "present", "Tui sốt"), fact("fever", "absent", "Hổng có sốt"),
                fact("diarrhea", "present", "triệu chứng tự bịa")], "slots": [], "answer": EMPTY_ANSWER, "unmapped": []}
        parsed = decode_contextual_turn(json.dumps(data), phrase)
        self.assertEqual([item["code"] for item in parsed["facts"]], ["cough"])
        self.assertEqual(parsed["rejected_items"], 3)
        with self.assertRaises(ValueError):
            decode_contextual_turn(json.dumps({**data, "answer": None}), phrase)

    def test_missing_schema_429_500_and_unresponsive_provider_preserve_case(self):
        self.chat("Tui bị ho khan.", consent=False)
        before = self.snapshot()["facts"]
        invalid = ApiReply(200, 12, {"choices": [{"finish_reason": "stop", "message": {"content": '{"intent":"unknown"}'}}]})
        for failure, status in ((invalid, "invalid_output"), (ApiReply(429, 12, failure="http_429"), "http_429"),
                                (ApiReply(500, 12, failure="http_500"), "http_500"),
                                (ApiReply(None, 12, failure="connection_error"), "connection_error")):
            with self.subTest(status=status), patch.dict(providers._failures, {}, clear=True), patch(
                    "semantic_cloud.api_request", return_value=failure) as api:
                result = self.chat("Tôi buồn quá.")
                self.assertEqual(result["facts"], before)
                self.assertEqual(result["processing"]["semantic"]["status"], status)
                api.assert_called_once()

    def test_foreground_timeout_and_safety_priority(self):
        release, finished = Event(), Event()

        def slow(*args, **kwargs):
            release.wait(4)
            finished.set()
            return completion()

        try:
            with patch.dict(os.environ, SEMANTIC_NLU_TIMEOUT="1"), patch("semantic_cloud.api_request", side_effect=slow) as api:
                start = monotonic()
                row = self.chat("Trong bụng tui khó chịu.")
                self.assertLess(monotonic() - start, 2)
                self.assertEqual(row["processing"]["semantic"]["status"], "timeout")
                self.assertEqual(row["facts"]["abdominal_discomfort"]["state"], "present")
                alert = self.chat("Tui khó thở và đau ngực ngay bây giờ.")
                self.assertTrue(alert["urgent"])
                self.assertEqual(alert["processing"]["semantic"]["status"], "safety_first")
                api.assert_called_once()
        finally:
            release.set()
            self.assertTrue(finished.wait(2))

    def test_contextual_write_conflict_cannot_reuse_answer_in_a_new_question(self):
        seed_case(self.client, {"code": "headache", "field": "duration", "text": "Bắt đầu khi nào?"})
        response = completion(answer={"question_id": "q2", "field": "onset", "value": "từ sáng", "evidence": "từ sáng"})
        with patch("semantic_cloud.api_request", return_value=response) as api, patch.object(
                web, "save_session", side_effect=web.ConcurrentTurn) as save:
            result = self.client.post("/api/chat", json={"message": "Nhớ ra rồi, từ sáng.", "cloud_consent": True})
        self.assertEqual(result.status_code, 409)
        self.assertNotIn("duration", self.snapshot()["facts"]["headache"])
        api.assert_called_once()
        save.assert_called_once()
