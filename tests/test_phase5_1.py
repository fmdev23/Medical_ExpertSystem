"""Đối chứng slot theo triệu chứng và ranh giới Shadow Mode."""

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import shadow_mode as shadow
from conversation import new_conversation
from scripts.evaluate_phase5_1 import evaluate
from test_app import unpack, web


class ConversationSlotsTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        path = str(Path(folder) / "qa.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=path, SECRET_KEY="qa-phase51"))
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                     DIAGNOSIS_MODEL="disabled", YAI_SHADOW_ENABLED="true"))
        self.addCleanup(web._store_cache.pop, path, None)
        self.client = web.app.test_client()

    def send(self, text):
        response = self.client.post("/api/chat", json={"message": text})
        self.assertEqual(response.status_code, 200)
        data = unpack(response)
        saved = self.client.get("/api/case").get_json()
        self.assertEqual((data["facts"], data["symptom_details"]), (saved["facts"], saved["symptom_details"]))
        return data

    def test_screenshot_flow_keeps_typed_slots_and_evidence(self):
        feel = self.send("Buồn quá.")
        self.assertEqual(feel["facts"], {})
        self.assertEqual(feel["primary_intent"], "emotional_support")
        start = self.send("Thấy hơi nhức đầu.")
        self.assertEqual(start["pending_question"]["target_symptom"], "headache")
        self.assertEqual(self.send("mới có hồi sáng nay")["pending_question"]["field"], "headache_side")
        where = self.send("Đau đầu ở 2 bên thái dương.")
        self.assertEqual(where["pending_question"]["field"], "headache_episode")
        self.assertIn("thái dương", where["reply"])
        length = self.send("Kéo dài khoảng vài giây rồi thôi.")
        fact = length["facts"]["headache"]
        self.assertEqual((fact["duration"], fact["location"], fact["episode_duration"]),
                         ("hồi sáng nay", "hai bên thái dương", "vài giây"))
        self.assertEqual(fact["slot_evidence"]["location"]["text"], "2 bên thái dương")
        self.assertNotIn("frequency", fact)
        other_sign = self.send("Ngoài ra tôi còn bị choáng khi đột ngột đứng dậy.")
        self.assertEqual(other_sign["facts"]["headache"], fact)
        self.assertEqual(other_sign["facts"]["dizziness"]["circumstance"], "khi đột ngột đứng dậy")
        self.assertIn("vài giây", self.client.get("/api/case").json["summary_text"])

    def test_pending_and_context_switch_only_bind_matching_answers(self):
        self.send("Tui hơi nhức đầu.")
        self.send("Cho tui hỏi cách học lập trình.")
        self.assertNotIn("duration", self.send("Hồi sáng nay á.")["facts"]["headache"])
        resumed = self.send("Thôi quay lại vụ đau đầu.")
        self.assertFalse(resumed["dialogue"]["pending_paused"])
        fact = self.send("Sáng nay mới bắt đầu đau.")["facts"]["headache"]
        self.assertEqual(fact["duration"], "Sáng nay")
        where = self.send("Bên trái nhé.")["facts"]["headache"]
        self.assertEqual(where["location"], "bên trái")
        self.assertEqual(where["duration"], "Sáng nay")
        self.assertEqual(self.send("Đau một chút rồi hết.")["facts"]["headache"]["episode_duration"], "một chút")

    def test_context_bound_slots_are_not_retried_after_write_conflict(self):
        for text in ("Vài giây thôi.", "Cả hai bên thái dương.", "Không phải sáng nay, từ hôm qua."):
            with self.subTest(text=text), patch("app.chat_turn", side_effect=web.ConcurrentTurn) as handler:
                response = self.client.post("/api/chat", json={"message": text})
                self.assertEqual(response.status_code, 409)
                handler.assert_called_once()

    def test_stating_an_off_topic_intention_preserves_the_medical_question(self):
        start = self.send("Tui 32 tuổi, tiểu rát với đi tiểu hoài.")
        self.assertEqual(start["pending_question"]["symptom"], "fever")
        aside = self.send("Tui muốn hỏi về tỷ giá với giá cổ phiếu.")
        self.assertEqual(aside["primary_intent"], "off_topic")
        self.assertFalse(aside["dialogue"]["pending_paused"])
        self.assertEqual(self.send("Dạ, hổng có nghen.")["facts"]["fever"]["state"], "absent")

    def test_correction_uses_unique_prior_onset_and_distinguishes_absence(self):
        self.send("Tui đau đầu từ sáng nay. Tui ho từ sáng nay.")
        both = self.send("Không phải sáng nay, từ hôm qua.")
        self.assertIn("triệu chứng nào", both["reply"])
        self.assertEqual({fact["duration"] for fact in both["facts"].values()}, {"từ sáng nay"})
        self.send("Giờ không còn ho nữa.")
        corrected = self.send("Không phải sáng nay, từ hôm qua.")
        self.assertEqual(corrected["facts"]["cough"]["state"], "resolved")
        self.assertEqual(corrected["facts"]["headache"]["duration"], "từ hôm qua")
        updated = self.send("Thực ra không phải đau đầu, chỉ hơi choáng.")
        self.assertEqual(updated["facts"]["headache"]["state"], "absent")
        self.assertEqual(updated["facts"]["dizziness"]["state"], "present")
        self.assertNotIn("không có đau đầu, chóng mặt", updated["reply"].lower())
        still = self.send("Má tui nhức đầu bên phải.")
        self.assertEqual(still["facts"], updated["facts"])

    def test_old_session_details_are_read_without_migration(self):
        old = new_conversation()
        old["facts"] = {"headache": {"state": "present", "turn": 1}}
        old["confirmed_symptoms"] = ["headache"]
        old["profile"] = {"headache_laterality": "trái", "headache_episode": "vai giay"}
        old["turn_count"] = 1
        with self.client.session_transaction() as session:
            session["sid"] = "phase51-legacy"
        with web.app.app_context():
            web.get_store().save("phase51-legacy", old)
        self.assertEqual(self.client.get("/api/case").json["symptom_details"][0]["details"][0]["value"], "bên trái")
        with web.app.app_context():
            self.assertEqual(web.get_store().load("phase51-legacy"), old)
        ended = self.send("Đau đầu nhưng giờ hết rồi.")
        self.assertEqual(ended["facts"]["headache"]["state"], "resolved")

    def test_ordinary_flask_never_calls_shadow_and_safety_has_one_copy_of_source(self):
        with patch("shadow_mode._request_json", side_effect=TimeoutError) as send_shadow:
            turn = self.send("Tui tiểu ra máu, còn má tui cũng tiểu ra máu.")
            self.assertFalse(turn["urgent"])
            self.assertEqual(turn["safety"]["review"][0]["action"], "same_day")
            self.assertEqual(turn["safety"]["other_person_review"][0]["action"], "same_day")
            self.assertEqual(turn["reply"].count("https://www.nhs.uk/symptoms/blood-in-urine/"), 1)
            alert = self.send("Tui thấy đau ngực và khó thở.")
            self.assertTrue(alert["urgent"])
            self.assertEqual(alert["results"], [])
            send_shadow.assert_not_called()


class ShadowBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, YAI_SHADOW_ENABLED="true", TOKENROUTER_API_KEY="qa-only",
                                     TOKENROUTER_MODEL=shadow.MODEL, TOKENROUTER_BASE_URL=shadow.BASE_URL))

    def test_gate_and_timeout_have_no_output_text_or_credentials(self):
        with patch.dict(os.environ, TOKENROUTER_API_KEY=""):
            with self.assertRaisesRegex(shadow.ShadowBlocked, "missing_api_key"):
                shadow.request_proposal("Tui ho.", {}, [])
        with patch.dict(os.environ, TOKENROUTER_BASE_URL="https://example.invalid/v1"):
            with self.assertRaisesRegex(shadow.ShadowBlocked, "unverified_endpoint_or_model"):
                shadow.request_proposal("Tui ho.", {}, [])
        with patch("shadow_mode._request_json", side_effect=TimeoutError("qa-only")) as mocked:
            response = shadow.request_proposal("Tui ho.", {}, [], timeout=0.25)
            self.assertEqual(response["status"], "timeout")
            self.assertIsNone(response["proposal"])
            self.assertNotIn("qa-only", json.dumps(response))
            self.assertEqual(mocked.call_args.args[0], shadow.BASE_URL + "/chat/completions")
            self.assertEqual(mocked.call_args.kwargs["timeout"], 0.25)

    def test_structured_output_checks_ids_literal_evidence_and_duplicate_codes(self):
        item = {"code": "cough", "state": "present", "subject": "self", "evidence": "ho"}
        proposal = {"intent": "medical_symptom", "subject": "self", "facts": [item], "slots": []}
        good = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}]}
        with patch("shadow_mode._request_json", return_value=good):
            self.assertEqual(shadow.request_proposal("Tui ho.", {}, [])["proposal"], proposal)
        echoed = {**proposal, "slots": [
            {"code": "cough", "field": "intensity", "value": "qa-only", "evidence": "ho"},
        ]}
        with patch("shadow_mode._request_json", return_value={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(echoed)}}],
        }):
            response = shadow.request_proposal("Tui ho.", {}, [])
            self.assertEqual((response["status"], response["proposal"]), ("invalid_output", None))
            self.assertNotIn("qa-only", json.dumps(response))
        for bad in ({"facts": [item, item]}, {"facts": [{**item, "code": "fake"}]},
                    {"facts": [{**item, "evidence": "nôn"}]}, {"diagnosis": "fake"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                shadow.decode_proposal(json.dumps({**proposal, **bad}), "Tui ho.")
        with self.assertRaises(ValueError):
            shadow.decode_proposal(json.dumps(proposal), "Mẹ tui ho, tui cũng ho.")
        for reply in ({}, {"choices": [{"finish_reason": "length"}]}):
            with patch("shadow_mode._request_json", return_value=reply):
                self.assertEqual(shadow.request_proposal("Tui ho.", {}, [])["status"], "invalid_output")

    def test_cannot_promote_other_subject_or_reinterpret_a_negation(self):
        proposal = {"facts": [
            {"code": "cough", "state": "present", "subject": "self", "evidence": "ho"},
            {"code": "headache", "state": "present", "subject": "self", "evidence": "đau đầu"},
        ], "slots": []}
        before = {"facts": {}, "followup": None}
        after = {"facts": {"headache": {"state": "absent"}}}
        snapshot = deepcopy(after)
        result = shadow.shadow_additions(proposal, "Má tui ho, còn tui không đau đầu.", before, after, "medical_symptom")
        self.assertEqual(result, {"facts": [], "slots": [], "rejected": 2})
        self.assertEqual(after, snapshot)

    def test_slot_target_is_typed_and_no_write_back_occurs(self):
        info = {"code": "headache", "field": "episode_duration", "value": "vài giây", "evidence": "vài giây"}
        sample = "Chỉ vài giây thôi."
        before = {"facts": {"headache": {"state": "present"}}, "followup": {"field": "headache_episode"}}
        after = {"facts": deepcopy(before["facts"])}
        result = shadow.shadow_additions({"facts": [], "slots": [info]}, sample, before, after, "clarification")
        self.assertEqual(result["slots"], [info])
        self.assertNotIn("episode_duration", after["facts"]["headache"])
        wrong = shadow.shadow_additions({"facts": [], "slots": [{**info, "field": "onset"}]},
                                        sample, before, after, "clarification")
        self.assertEqual(wrong["rejected"], 1)
        before["dialogue"] = {"pending_paused": True}
        result = shadow.shadow_additions({"facts": [], "slots": [info]}, sample, before, after, "clarification")
        self.assertEqual(result["slots"], [])


class ShadowBenchmarkTests(unittest.TestCase):
    def test_paired_scores_use_the_same_turns_and_label_checks(self):
        spec = {"text": "Tui ho.", "facts": {"cough": "present"}, "intent": "medical_symptom", "subject": "self"}
        state = {"facts": {"cough": {"state": "present"}}, "results": [], "safety": {}, "urgent": False}
        answer = {**state, "primary_intent": "medical_symptom",
                  "language_entities": [{"entity_type": "SYMPTOM", "experiencer": "self"}]}
        origins = {"ok": "synthetic", "timeout": "synthetic", "reproduced": "capture"}
        cases = [{"id": name, "group": "direct", "source": origin, "turns": [spec]} for name, origin in origins.items()]
        rows = [{"id": name, "turn": 1, "ms": 10, "status": 200, "answer": answer, "saved": state} for name in origins]
        responses = [
            {"status": "ok", "latency_ms": 20, "proposal":
             {"intent": "medical_symptom", "subject": "self", "facts": [], "slots": []}},
            {"status": "timeout", "latency_ms": 400, "proposal": None},
        ]
        with patch("scripts.evaluate_phase5_1.provider_configuration"), patch(
                "scripts.evaluate_phase5_1.request_proposal", side_effect=responses) as request:
            result = evaluate(cases, rows, tokenrouter=True)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["A"]["all"]["counts"]["passed"], 3)
        paired = result["paired"]["direct"]
        self.assertEqual([paired[mode]["counts"]["rows"] for mode in "ABC"], [1, 1, 1])
        self.assertEqual([paired[mode]["counts"]["passed"] for mode in "ABC"], [1, 0, 1])
        quality = result["shadow"]["groups"]["direct"]
        self.assertEqual((quality["eligible"], quality["attempted"], quality["timeout_rate"]), (2, 2, 0.5))
        self.assertEqual(state["facts"], {"cough": {"state": "present"}})


if __name__ == "__main__":
    unittest.main()
