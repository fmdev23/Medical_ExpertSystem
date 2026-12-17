"""Independent regression checks for mixed turns and server-side demo routing."""

import json
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cloud_api import ApiReply
import providers
from scripts.evaluate_phase5_3_1 import seed_case
from test_app import unpack, web


def completion(*, style="reflect", affect=()):
    value = {"intent": "medical_symptom", "subject": "self", "facts": [], "slots": [], "unmapped": [],
             "answer": {"question_id": "", "field": "", "value": "", "evidence": ""},
             "intents": ["medical_symptom", "emotional_support"], "affect": list(affect), "style": style}
    return ApiReply(200, 25, {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
                              "usage": {"prompt_tokens": 1700, "completion_tokens": 80}})


class MultilabelTurnTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(prefix="yai-p532-"))
        db = str(Path(folder) / "sessions.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=db))
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="disabled", APP_ENV="development", ALLOW_CLOUD_CHAT="false",
                                     DIAGNOSIS_MODEL="disabled", YAI_TRACE_TURNS="1"))
        self.enterContext(patch.dict(providers._failures, {}, clear=True))
        self.addCleanup(web._store_cache.pop, db, None)
        self.client = web.app.test_client()

    def chat(self, message, **options):
        response = self.client.post("/api/chat", json={"message": message, **options})
        self.assertEqual(response.status_code, 200)
        return unpack(response)

    def cloud(self, environment="development"):
        return patch.dict(os.environ, CHAT_PROVIDER="semantic", ALLOW_CLOUD_CHAT="true", APP_ENV=environment,
                          GROQ_MODEL="openai/gpt-oss-20b", GROQ_API_KEY="qa-placeholder",
                          GROQ_BASE_URL="https://api.groq.com/openai/v1")

    def test_mixed_turn_retains_affect_without_clinicalizing_it(self):
        row = self.chat("Tui mệt rã rời, mà trong bụng còn khó chịu. Tui thấy rầu quá, chẳng có hứng làm gì.")
        self.assertEqual(set(row["facts"]), {"fatigue", "abdominal_discomfort"})
        language = row["processing"]["turn_semantics"]
        self.assertEqual(set(language["intents"]), {"medical_symptom", "emotional_support"})
        self.assertEqual({item["kind"] for item in language["affect"]}, {"sadness", "low_motivation"})
        self.assertRegex(row["reply"], "buồn|rầu")
        self.assertLessEqual(row["reply"].count("?"), 1)
        self.chat("Tui chỉ bổ sung là không sốt.")
        saved = self.client.get("/api/case").json
        self.assertEqual({item["kind"] for item in saved["affect_context"]}, {"sadness", "low_motivation"})
        self.chat("Giờ tui không còn buồn.")
        self.assertNotIn("sadness", {item["kind"] for item in self.client.get("/api/case").json["affect_context"]})

    def test_knowledge_question_cannot_fill_case_but_adjacent_report_can(self):
        text = "Khó nuốt là gì? Riêng tui đang ho khan, tui cũng hơi lo."
        row = self.chat(text)
        self.assertEqual(set(row["facts"]), {"cough"})
        self.assertEqual(row["facts"]["cough"]["state"], "present")
        semantics = row["processing"]["turn_semantics"]
        self.assertEqual(set(semantics["intents"]), {"medical_symptom", "health_information", "emotional_support"})
        self.assertEqual({item["kind"] for item in semantics["affect"]}, {"worry"})
        self.assertTrue(all(item["evidence"] in text for item in semantics["mentions"]))
        self.assertIn("nhs.uk", row["reply"])

    def test_typed_prefix_can_coexist_with_new_symptom_and_emotion(self):
        self.chat("Tui nhức đầu ở trán.")
        row = self.chat("Từ chiều qua. Nay tui còn buồn nôn, tui hơi lo nữa.")
        self.assertEqual(row["facts"]["headache"]["duration"].lower(), "từ chiều qua")
        self.assertNotIn("duration", row["facts"]["nausea"])
        semantics = row["processing"]["turn_semantics"]
        self.assertEqual(semantics["answer"]["field"], "onset")
        self.assertEqual(semantics["answer"]["target"], "headache")
        self.assertEqual(set(semantics["intents"]), {"medical_symptom", "clarification", "emotional_support"})

    def test_mild_answer_without_diacritics_and_unequivocal_self_report(self):
        seed_case(self.client, {"code": "headache", "field": "severity", "text": "Bạn đau mức nào?"})
        row = self.chat("Cung hoi hoi thoi, nhung tui lo lang qua.")
        self.assertEqual(row["facts"]["headache"]["severity"], "low")
        self.assertEqual([o["kind"] for o in row["processing"]["turn_semantics"]["affect"]], ["worry"])
        self.assertIn("nhẹ", row["reply"])

    def test_quoted_fever_and_real_uncle_are_separate_from_self(self):
        row = self.chat("Câu 'Tui bị sốt' là ví dụ. Chứ tui chỉ bị nghẹt mũi.")
        self.assertEqual(set(row["facts"]), {"runny_nose"})
        row = self.chat("Chú tui đang ho, còn tui đau đầu.")
        self.assertEqual(set(row["facts"]), {"runny_nose", "headache"})

    def test_status_history_links_each_change_to_its_own_evidence(self):
        self.chat("Tui đau đầu và đau bụng.")
        self.chat("Giờ đầu hết đau rồi, bụng vẫn đau.")
        saved = self.client.get("/api/case").json
        events = saved["fact_transitions"]
        recent = [e for e in events if e["turn"] == saved["turn"]]
        self.assertEqual([(e["code"], e["from"], e["to"]) for e in recent], [("headache", "present", "resolved")])
        self.assertIn("hết đau", recent[0]["evidence"])
        self.assertEqual(saved["facts"]["abdominal_pain"]["state"], "present")

    def test_words_for_food_and_a_measurement_do_not_create_emotion(self):
        for message in ("Tui ăn rau rồi nhìn thấy số đo trên đồng hồ.", "Lo lắng là gì", "Tui không buồn, chỉ buồn ngủ."):
            with self.subTest(message=message):
                row = self.chat(message)
                self.assertFalse(row["processing"]["turn_semantics"]["affect"])
                self.assertFalse(row["facts"])

    def test_demo_uses_one_structured_call_without_frontend_preference(self):
        proposal = completion(affect=[{"kind": "sadness", "evidence": "rầu"}])
        with self.cloud(), patch("semantic_cloud.api_request", return_value=proposal) as network:
            page = self.client.get("/").get_data(as_text=True)
            self.assertNotIn('id="cloudConsent"', page)
            self.assertIn("Demo dữ liệu giả lập", page)
            row = self.chat("Tui đau đầu và rầu lắm.")
        network.assert_called_once()
        body = network.call_args.kwargs["body"]
        self.assertEqual(body["response_format"]["json_schema"]["schema"]["properties"]["style"]["type"], "string")
        self.assertEqual(row["processing"]["wording_plan"]["status"], "validated_style")
        self.assertIn("cơ thể cũng khó chịu", row["reply"])
        self.assertEqual(row["processing"]["semantic"]["usage"]["prompt_tokens"], 1700)

    def test_pairwise_symptom_assertion_dialect_and_secondary_clause(self):
        signs = (("đau đầu", "headache"), ("ho khan", "cough"), ("buồn nôn", "nausea"))
        assertions = (("đang", "present"), ("không bị", "absent"), ("hồi trước từng", "unknown"))
        subjects = ("Tôi", "Tui", "Minh")
        tails = ("", " Tui thấy rất rầu.", " Má tui đang đau tai.")
        from nlp import fold_text

        for a, b in product(range(3), repeat=2):
            sign, code = signs[a]
            verb, state = assertions[b]
            dialect, context = (a + b) % 3, (a + 2*b) % 3
            text = f"{subjects[dialect]} {verb} {sign}." + tails[context]
            if dialect == 2:
                text = fold_text(text)
            with self.subTest(code=code, state=state, dialect=dialect, secondary=context):
                self.client = web.app.test_client()
                row = self.chat(text)
                self.assertEqual({k: v["state"] for k, v in row["facts"].items()}, {code: state})
                self.assertEqual(bool(row["processing"]["turn_semantics"]["affect"]), context == 1)

    def test_reported_improvement_stays_attached_to_its_mention(self):
        row = self.chat("Tui đau lưng đỡ hơn khi ngồi nghỉ, còn tui đang buồn nôn.")
        mentions = {m["code"]: m for m in row["processing"]["turn_semantics"]["mentions"]}
        self.assertEqual(mentions["back_pain"]["modifiers"][0]["condition"], "ngồi nghỉ")
        self.assertEqual(mentions["back_pain"]["modifiers"][0]["direction"], "relieving")
        self.assertFalse(mentions["nausea"]["modifiers"])

    def test_provider_cannot_attach_concern_to_a_denied_physical_symptom(self):
        with self.cloud(), patch("semantic_cloud.api_request", return_value=completion()):
            row = self.chat("Tui đang căng thẳng, không bị đau đầu.")
        self.assertEqual(row["facts"]["headache"]["state"], "absent")
        self.assertNotIn("cơ thể cũng khó chịu", row["reply"])

    def test_explicit_backend_opt_out_and_production_have_no_implicit_call(self):
        with self.cloud(), patch("semantic_cloud.api_request") as network:
            self.chat("Tui đang đau đầu.", cloud_consent=False)
            with self.cloud("production"):
                self.chat("Tui đang đau bụng.")
        network.assert_not_called()

    def test_api_failure_and_emergency_remain_local(self):
        with self.cloud(), patch("semantic_cloud.api_request", return_value=ApiReply(429, 12, failure="http_429")) as network:
            mixed = self.chat("Tui mệt mỏi và rầu lắm.")
            danger = self.chat("Tui bị đau ngực, khó thở ngay bây giờ.")
        self.assertEqual(mixed["facts"]["fatigue"]["state"], "present")
        self.assertIn("rầu", mixed["reply"])
        self.assertNotIn("wording_plan", mixed["processing"])
        self.assertTrue(danger["urgent"])
        self.assertEqual(danger["processing"]["semantic"]["status"], "safety_first")
        network.assert_called_once()
