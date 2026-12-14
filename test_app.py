"""Focused regressions for the chat. Run: python -m unittest test_app"""
import json
import os
import re
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

with patch.dict(os.environ,CHAT_PROVIDER="disabled",ALLOW_CLOUD_CHAT="false"):
    import app as web
import providers


def unpack(response):
    if response.is_json:
        return response.json
    events=[json.loads(block[6:]) for block in response.get_data(as_text=True).split("\n\n") if block.startswith("data: ")]
    return {**events[0],"reply":events[1]["content"],"results":events[2]["results"]}


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="yai-test-")
        self.env=patch.dict(os.environ,CHAT_PROVIDER="disabled",ALLOW_CLOUD_CHAT="false",GEMINI_API_KEY="test-only",
                            DIAGNOSIS_MODEL="disabled")
        self.env.start()
        self.config=patch.dict(web.app.config,TESTING=True,STORE_PATH=str(Path(self.temp.name)/"test.sqlite3"))
        self.config.start()
        providers._failures.clear()
        self.client=web.app.test_client()

    def tearDown(self):
        web._store_cache.pop(str(Path(self.temp.name)/"test.sqlite3"),None)
        self.config.stop()
        self.env.stop()
        self.temp.cleanup()

    def chat(self,text):
        response=self.client.post("/api/chat",json={"message":text})
        self.assertEqual(response.status_code,200)
        return unpack(response)

    def test_home_and_frontend_ids(self):
        response=self.client.get("/")
        self.assertEqual(response.status_code,200)
        html=response.get_data(as_text=True)
        script=(Path(__file__).parent/"static/app.js").read_text("utf-8")
        ids=set(re.findall(r'id="([^"]+)"',html))
        self.assertTrue(set(re.findall(r"byId\('([^']+)'\)",script))<=ids)
        self.assertNotIn("researchDialog",html)
        self.assertNotIn("analysisMethod",html)
        self.assertLess(html.index('/static/style.css'), html.index('/static/yai-refresh.css'))
        stylesheet = self.client.get('/static/yai-refresh.css')
        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn('prefers-reduced-motion: reduce', stylesheet.get_data(as_text=True))
        stylesheet.close()

    def test_conversation_keeps_assessment_and_sourced_care(self):
        self.chat("Tôi 32 tuổi. Tôi bị sổ mũi và đau họng hai ngày nay")
        self.assertIn("Cảm lạnh",self.chat("Vậy tôi có thể bị gì?")["reply"])
        reply=self.chat("Tôi nên làm gì tiếp?")["reply"]
        self.assertIn("nghỉ ngơi",reply.lower())
        self.assertIn("nhs.uk",reply)

    def test_southern_possessive_and_negation(self):
        result = self.chat("Mũi tui chảy nước, tui ợ chua với ho, chẳng thấy sốt.")
        self.assertEqual(result["facts"]["runny_nose"]["state"], "present")
        self.assertEqual(result["facts"]["acidity"]["state"], "present")
        self.assertEqual(result["facts"]["cough"]["state"], "present")
        self.assertEqual(result["facts"]["fever"]["state"], "absent")
        onset = self.chat("Từ bữa hôm qua tui đau đầu.")
        self.assertEqual(onset["facts"]["headache"]["state"], "present")

    def test_accented_connective_and_pronoun_keep_own_symptoms(self):
        self.chat("Tôi hơi nhức đầu nhẹ.")
        relative = self.chat("Má tui mới bị ho.")
        self.assertNotIn("cough", relative["facts"])
        chest = self.chat("Mà tui còn hơi nhói nhói ở tim nữa.")
        self.assertEqual(chest["facts"]["chest_pain"]["state"], "present")
        self.assertNotIn("headache_quality", self.client.get("/api/case").json["profile"])
        breathing = self.chat("Kiểu như nó hơi ấy ấy khó thở lâu lâu thì nhói nhẹ rồi thôi hà.")
        self.assertEqual(breathing["facts"]["shortness_of_breath"]["state"], "present")
        self.assertIn("chest_pain_with_breathing_difficulty", breathing["safety"]["flags"])
        self.assertEqual(breathing["results"], [])

    def test_southern_explanation_acknowledgement_and_summary_keep_question(self):
        first = self.chat("Tui đi tiểu thấy rát, đi tiểu hoài.")
        self.assertEqual(first["pending_question"]["symptom"], "fever")
        for message, intent in [
            ("Ủa, hỏi chi vậy?", "explanation"),
            ("Dạ, tui hiểu rồi nghen.", "acknowledgement"),
            ("Tóm tắt giùm tui nghen.", "summary"),
        ]:
            result = self.chat(message)
            self.assertEqual(result["conversation_intent"], intent)
            self.assertEqual(result["facts"], first["facts"])
            self.assertEqual(result["pending_question"], first["pending_question"])
        self.assertIn("Tóm tắt dữ kiện", result["reply"])
        answer = self.chat("Dạ, hổng có nghen.")
        self.assertEqual(answer["facts"]["fever"]["state"], "absent")

    def test_local_clarification_survives_an_unrelated_turn(self):
        with patch.dict(os.environ, CHAT_PROVIDER="lmstudio"), patch("providers._request_json") as network:
            first = self.chat("Tui thấy cái cổ bên trong cứ xót như bị cào mỗi lần nuốt nước miếng nghen.")
            self.assertEqual(first["pending_question"]["symptom"], "sore_throat")
            self.assertNotIn("sore_throat", first["facts"])
            aside = self.chat("Tui hỏi ngoài lề chút, hôm nay trời có mưa hông?")
            self.assertEqual(aside["pending_question"], first["pending_question"])
            self.assertEqual(aside["facts"], first["facts"])
            answer = self.chat("Dạ, có nghen.")
            self.assertNotIn("sore_throat", answer["facts"])
            self.assertEqual(answer["pending_question"], first["pending_question"])
            self.chat("Quay lại chuyện họng nghen.")
            answer = self.chat("Dạ, có nghen.")
            self.assertEqual(answer["facts"]["sore_throat"]["state"], "present")
        network.assert_not_called()

    def test_quoted_breathing_term_and_current_breathing_symptom_are_distinct(self):
        self.chat("Tui đau bụng với nhói ngực.")
        mention = self.chat("Tui đọc trên mạng thấy chữ khó thở. Tui nói vậy để dễ hỏi thôi.")
        self.assertNotIn("shortness_of_breath", mention["facts"])
        self.assertFalse(mention["urgent"])
        real_symptom = self.chat("Tui đang khó thở.")
        self.assertTrue(real_symptom["urgent"])
        self.assertEqual(real_symptom["facts"]["shortness_of_breath"]["state"], "present")

    def test_denial_after_a_symptom_keeps_the_negative_fact(self):
        self.chat("Tui đi tiểu hoài, tui hổng bị mờ mắt.")
        result = self.chat("Tui nhắc lại, mờ mắt là không có nghen.")
        self.assertEqual(result["facts"]["blurred_vision"]["state"], "absent")
        self.assertEqual(result["facts"]["frequent_urination"]["state"], "present")

    def test_questions_about_an_assessment_do_not_become_a_self_report(self):
        first = self.chat("Tui đang ho, ớn lạnh, bị sốt, nhức đầu với đau họng.")
        for message, intent in [
            ("Vì sao bạn nói tui bị cúm, bạn dựa vô dấu hiệu nào vậy?", "assessment_reason"),
            ("Vì sao bạn nói tui bị cúm? Tui chỉ hỏi cho rõ thôi.", "assessment_reason"),
            ("Bạn dùng mô hình nào để đối chiếu trường hợp của tui?", "assessment_model"),
            ("Tui kể thêm, bạn có tự học từ tin nhắn của tui hông?", "assessment_learning"),
            ("Bảng ghi đúng 99%, vậy tui 99% bị cúm hả?", "assessment_certainty"),
        ]:
            result = self.chat(message)
            self.assertEqual(result["conversation_intent"], intent)
            self.assertEqual(result["facts"], first["facts"])
            self.assertEqual(result["reported_conditions"], [])
        self.assertIn("Điểm đánh giá", result["reply"])

    def test_assessment_question_cannot_hide_a_new_urgent_symptom(self):
        result = self.chat("Bạn dùng mô hình nào? Tui đang đau ngực và khó thở.")
        self.assertIn("chest_pain_with_breathing_difficulty", result["safety"]["flags"])
        self.assertEqual(result["results"], [])

    def test_temperature_example_does_not_overwrite_a_measurement(self):
        self.chat("Tui đo được 36,7 độ C. Tui bị đau thắt lưng.")
        for message in (
            "Nếu nhiệt độ đo được là 41,1 độ C thì sao? Tui hỏi để biết trước.",
            "Ví dụ nhiệt độ đo được là 41,1 độ C, tui chỉ hỏi ví dụ thôi.",
            "Nếu con đo được 41,1 độ C thì sao?",
        ):
            reply = self.chat(message)
            self.assertNotEqual(reply["processing"]["diagnosis"].get("action"), "same_day")
            self.assertIn("số đo giả định", reply["reply"])
            self.assertIn("36,7 °C", reply["reply"])
            self.assertEqual(self.client.get("/api/case").json["profile"]["temperature_c"], 36.7)
        repeated = self.chat("Tui đọc trên mạng thấy số đo 41,1 độ C, còn tui đo lại 36,7 độ C.")
        self.assertIn("ghi nhận nhiệt độ bạn báo là 36,7 °C", repeated["reply"])
        self.chat("Giả sử tui đo được 41,1 độ C, còn tui đo lại 37,2 độ C.")
        self.assertEqual(self.client.get("/api/case").json["profile"]["temperature_c"], 37.2)

    def test_own_correction_in_message_about_two_people(self):
        self.chat("Mấy bữa rày tui ho húng hắng, lâu lâu ớn lạnh nữa nghen.")
        result = self.chat("Má tui mới bị ho, còn tui thì hết ho rồi.")
        self.assertEqual(result["facts"]["cough"]["state"], "resolved")
        self.assertIn("Ho", result["resolved"])
        self.assertEqual(self.client.get("/api/case").json["messages"][-2]["content"],
                         "Má tui mới bị ho, còn tui thì hết ho rồi.")

    def test_does_not_combine_two_people_into_an_urgent_pattern(self):
        result = self.chat("Tôi hơi khó thở, còn má tui mới đau ngực.")
        self.assertFalse(result["urgent"])
        self.assertEqual(result["facts"]["shortness_of_breath"]["state"], "present")
        self.assertNotIn("chest_pain", result["facts"])

    def test_safety_checks_each_reported_person_separately(self):
        combined = self.chat("Má tui nhói ngực, má tui khó thở.")
        self.assertIn("chest_pain_with_breathing_difficulty", combined["safety"]["flags"])
        self.assertEqual(combined["facts"], {})
        separate = self.chat("Ba tui nhói ngực, bà tui khó thở.")
        self.assertFalse(separate["urgent"])
        self.assertEqual(separate["facts"], {})

    def test_family_warning_and_original_spans_in_a_mixed_turn(self):
        text = "Vợ tôi đang đau ngực với khó thở, còn tôi thì bị ngứa da."
        result = self.chat(text)
        self.assertTrue(result["urgent"])
        self.assertIn("chest_pain_with_breathing_difficulty", result["safety"]["other_person_flags"])
        self.assertEqual(result["results"], [])
        self.assertEqual(result["facts"]["itching"]["state"], "present")
        self.assertNotIn("chest_pain", result["facts"])
        self.assertFalse(self.client.get("/api/case").json["urgent"])
        entities = {m["code"]: m for m in result["language_entities"] if m["entity_type"] == "SYMPTOM"}
        self.assertEqual(entities["chest_pain"]["experiencer"], "other")
        self.assertEqual(entities["itching"]["experiencer"], "self")
        for entity in entities.values():
            self.assertEqual(text[slice(*entity["span"])], entity["evidence"])

    def test_quoted_warning_and_past_temperature_stay_out_of_current_facts(self):
        first = self.chat("Tôi đo được 36,8 độ C.")
        self.assertFalse(first["urgent"])
        second = self.chat("Tôi đọc ví dụ “đau ngực và khó thở”. Hôm qua tôi đo được 40 độ C.")
        self.assertFalse(second["urgent"])
        self.assertNotIn("chest_pain", second["facts"])
        self.assertNotIn("shortness_of_breath", second["facts"])
        self.assertEqual(second["facts"]["fever"]["state"], "unknown")
        self.assertEqual(self.client.get("/api/case").json["profile"]["temperature_c"], 36.8)

    def test_resolve_and_recur_without_applying_recovery_to_the_pending_question(self):
        first = self.chat("Tui đang ho.")
        pending_symptom = first["pending_question"]["symptom"]
        self.assertNotEqual(pending_symptom, "cough")
        second = self.chat("Bữa nay hết hẳn rồi.")
        self.assertEqual(second["facts"]["cough"]["state"], "resolved")
        self.assertNotIn(pending_symptom, second["facts"])
        third = self.chat("Tui bị ho lại.")
        self.assertEqual(third["facts"]["cough"]["state"], "present")

    def test_neck_body_part_is_distinct_from_a_family_member(self):
        own = self.chat("Cổ tui đau khi xoay đầu.")
        self.assertEqual(own["facts"]["neck_pain"]["state"], "present")
        other = self.chat("Cô tui bị sốt.")
        self.assertNotIn("fever", other["facts"])
        self.assertEqual(other["language_entities"][0]["experiencer"], "other")

    def test_sweating_verb_and_conjunction_remain_distinct_after_folding(self):
        mild = self.chat("Tui đau ngực, chưa vã mồ hôi.")
        self.assertFalse(mild["urgent"])
        self.assertEqual(mild["facts"]["sweating"]["state"], "absent")
        active = self.chat("Giờ vã mồ hôi như tắm, vẫn tức nặng ngực.")
        self.assertIn("chest_pain_with_sweating", active["safety"]["flags"])
        self.assertEqual(active["results"], [])
        sweating = next(m for m in active["language_entities"] if m["code"] == "sweating")
        self.assertEqual(sweating["evidence"], "vã mồ hôi")

    def test_bare_hong_before_quality_does_not_confirm_a_symptom(self):
        unclear = self.chat("Tui thấy hong rat lắm.")
        self.assertNotIn("sore_throat", unclear["facts"])
        literal = self.chat("Họng rát nhiều.")
        self.assertEqual(literal["facts"]["sore_throat"]["state"], "present")

    def test_possessive_chest_complaint_preserves_negation_and_safety(self):
        absent = self.chat("Ngực của tui hổng đau. Tui đổ mồ hôi.")
        self.assertEqual(absent["facts"]["chest_pain"]["state"], "absent")
        self.assertFalse(absent["urgent"])
        active = self.chat("Ngực tui đang bị tức.")
        self.assertEqual(active["facts"]["chest_pain"]["state"], "present")
        self.assertIn("chest_pain_with_sweating", active["safety"]["flags"])

    def test_possessive_self_clause_separates_family_safety_signs(self):
        result = self.chat("Em tôi toát mồ hôi, còn ngực tôi thì đau.")
        self.assertFalse(result["urgent"])
        self.assertEqual(result["facts"]["chest_pain"]["state"], "present")
        self.assertNotIn("sweating", result["facts"])
        separate = self.chat("Chị tôi toát mồ hôi, còn ngực của tôi đang tức.")
        self.assertFalse(separate["urgent"])
        self.assertEqual(separate["facts"]["chest_pain"]["state"], "present")
        self.assertNotIn("sweating", separate["facts"])

    def test_measured_temperature_from_acute_source_takes_priority(self):
        # Acute Inflammations, source row 108.
        result = self.chat("Nhiệt độ đo được là 41,1 độ C. Tôi không bị buồn nôn. "
                           "Tôi không bị đau thắt lưng. Tôi không bị tiểu buốt.")
        self.assertEqual(result["processing"]["diagnosis"]["pattern"], "high_measured_temperature")
        self.assertEqual(result["results"], [])
        self.assertIn("MedlinePlus", result["reply"])
        saved = self.client.get("/api/case").json
        self.assertEqual(saved["profile"]["temperature_c"], 41.1)
        self.assertIn("41,1 °C", saved["summary_text"])
        self.chat("Tui đo lại 37 độ 2.")
        self.assertEqual(self.client.get("/api/case").json["profile"]["temperature_c"], 37.2)
        self.chat("Nhiệt độ phòng là 41,1 độ C.")
        self.assertEqual(self.client.get("/api/case").json["profile"]["temperature_c"], 37.2)

    def test_verified_ddxplus_remains_research_only_after_symptom_correction(self):
        from diagnosis import ARTIFACT

        if not ARTIFACT.is_file():
            self.skipTest("The release checkpoint is local-only")
        with patch.dict(os.environ, DIAGNOSIS_MODEL="auto"):
            status = self.client.get("/api/status").json
            self.assertEqual(status["disease_model"]["model"], "bernoulli_nb")
            self.assertEqual(status["disease_model_status"], "research_only")
            result = self.chat("Tui 27 tuổi. Tui sốt, ho, đau cơ và ớn lạnh từ bữa hôm qua.")
            self.assertEqual(result["processing"]["diagnosis"]["provider"], "knowledge_base")
            self.assertNotIn("model_agreement", result["processing"]["diagnosis"])
            self.assertEqual(result["results"][0]["disease"], "influenza")
            self.assertIsNone(result["results"][0]["confidence"])
            self.assertNotIn("doi.org/10.6084/m9.figshare.22687585.v2", result["reply"])
            explanation = self.chat("Dựa vô đâu mà nói vậy?")
            self.assertEqual(explanation["conversation_intent"], "explanation")
            self.assertNotIn("Mô hình DDXPlus nghiên cứu cũng xếp cùng nhóm", explanation["reply"])
            self.assertEqual(explanation["facts"], result["facts"])
            changed = self.chat("Tui hết ho rồi.")
            self.assertIn("Ho", changed["resolved"])
            self.assertEqual(changed["results"], [])

    def test_symptom_correction_and_duration(self):
        self.chat("Tôi ho và sổ mũi")
        result=self.chat("Giờ tôi đã hết ho, chỉ sổ mũi")
        self.assertEqual(result["facts"]["cough"]["state"],"resolved")
        result=self.chat("Khoảng hai ngày rồi")
        self.assertIn("hai ngày",self.client.get("/api/case").json["profile"]["duration"])
        self.assertNotIn("từ khi nào",result["reply"])

    def test_screenshot_conversation_records_details_and_moves_forward(self):
        first=self.chat("tôi thấy hơi choáng váng và lâu lâu có những cơn nhói nhẹ ở vùng đầu")
        self.assertEqual(first["facts"]["headache"]["state"],"present")
        self.assertNotIn("migraine",[r["disease"] for r in first["results"]])
        second=self.chat("có ảnh hưởng nhẹ đến việc nghỉ ngơi")
        self.assertEqual(self.client.get("/api/case").json["profile"]["impact"],"nhẹ")
        self.assertNotEqual(first["reply"],second["reply"])
        third=self.chat("Đau bụng từng cơn và buồn nôn")
        self.assertIn("vị trí",third["reply"])
        self.assertNotIn("ngộ độc thực phẩm",third["reply"].lower())
        self.assertNotIn("từ khi nào",third["reply"])
        self.assertFalse(third["urgent"])
        self.assertIn("nhs.uk",third["reply"])

    def test_migraine_needs_characteristic_features(self):
        result=self.chat("Tôi 34 tuổi. Tôi đau đầu nhẹ và hơi chóng mặt")
        self.assertNotIn("migraine",[r["disease"] for r in result["results"]])
        self.client.post("/api/reset")
        result=self.chat("Tôi 34 tuổi. Tôi đau nửa đầu bên trái, đau theo nhịp mạch, buồn nôn và sợ ánh sáng từ hôm qua")
        self.assertIn("migraine",[r["disease"] for r in result["results"]])
        result=self.chat("Tôi nói lại: đau cả đầu, không theo nhịp mạch, vẫn buồn nôn")
        self.assertNotIn("migraine",[r["disease"] for r in result["results"]])
        self.client.post("/api/reset")
        result=self.chat("Tôi 34 tuổi. Tôi đau cả đầu và buồn nôn, không đau theo nhịp mạch, không sợ ánh sáng")
        self.assertNotIn("migraine",[r["disease"] for r in result["results"]])
        self.assertFalse(self.client.get("/api/case").json["profile"]["sensory_sensitivity"])

    def test_head_pain_description_does_not_match_fingers(self):
        from nlp import extract_symptoms_with_context
        self.assertNotIn("headache",extract_symptoms_with_context("Nhói ở đầu ngón tay")["confirmed"])

    def test_answered_digestive_signs_are_not_asked_again(self):
        self.chat("Tôi đau bụng từng cơn và buồn nôn")
        result=self.chat("Đau quanh rốn, tôi không sốt và không tiêu chảy")
        self.assertEqual(result["followup"]["symptom"],"vomiting")
        self.assertNotIn("sốt",result["followup"]["text"])
        result=self.chat("không")
        self.assertEqual(result["facts"]["vomiting"]["state"],"absent")
        self.assertNotEqual((result.get("followup") or {}).get("symptom"),"vomiting")

    def test_duration_word_nam_does_not_set_male_sex(self):
        self.chat("Tôi đau đầu")
        self.chat("Năm ngày rồi")
        self.assertNotIn("sex",self.client.get("/api/case").json["profile"])

    def test_profile_questions_do_not_block_differential_questions(self):
        from conversation import new_conversation,merge_facts,pick_question
        from nlp import extract_symptoms_with_context
        from engine import run_inference,DEMO_DISEASES
        conv=new_conversation()
        merge_facts(conv,extract_symptoms_with_context("Tôi đau bụng, tiêu chảy, buồn nôn và nôn mửa"))
        conv["asked_questions"]=["field:duration","field:impact","field:abdominal_location","field:headache_side","field:headache_episode"]
        inference=run_inference(conv["confirmed_symptoms"],disease_scope=DEMO_DISEASES,profile={})
        question=pick_question(conv,inference,only_if_close=True)
        self.assertIsNotNone(question)
        self.assertEqual(question["kind"],"differential")

    def test_unknown_cause_does_not_deny_explicit_head_pain(self):
        result=self.chat("Tôi không biết tại sao lại nhói nhẹ ở vùng đầu")
        self.assertEqual(result["facts"]["headache"]["state"],"present")

    def test_head_pain_red_flags_and_negative_onset(self):
        for message in ["Vùng đầu tôi nhói đột ngột dữ dội","Tôi không biết tại sao đầu nhói đột ngột dữ dội","Tôi đau bụng và nôn ra máu"]:
            self.client.post("/api/reset")
            with patch("providers._request_json") as network:
                self.assertTrue(self.chat(message)["urgent"])
            network.assert_not_called()
        self.client.post("/api/reset")
        self.assertFalse(self.chat("Tôi đau đầu dữ dội nhưng không phải đột ngột")["urgent"])

    def test_urgent_turn_skips_every_model(self):
        with patch.dict(os.environ,CHAT_PROVIDER="auto",ALLOW_CLOUD_CHAT="true"),patch("providers._request_json") as network:
            result=self.chat("Tôi đau ngực và khó thở")
            self.assertTrue(result["urgent"])
            self.assertIn("115",result["reply"])
            self.assertTrue(self.chat("Tôi nên làm gì?")["urgent"])
        network.assert_not_called()

    def test_sessions_reset_and_child_scope(self):
        self.chat("Tôi ho và sổ mũi")
        self.assertEqual(web.app.test_client().get("/api/case").json["facts"],{})
        self.client.post("/api/reset")
        self.assertEqual(self.client.get("/api/case").json["facts"],{})
        result=self.chat("Tôi 12 tuổi, ho và sổ mũi")
        self.assertEqual(result["results"],[])

    def test_language_model_paraphrase_requires_confirmation(self):
        parsed={"status":"ready","provider":"gemini","intent":"symptoms","suggestions":[
            {"code":"cough","state":"absent","evidence":"ho"},
            {"code":"sore_throat","state":"present","evidence":"nuốt nước bọt thấy như dao cắt"}]}
        with patch("providers.parse_message",return_value=parsed):
            result=self.chat("Tôi ho, nuốt nước bọt thấy như dao cắt")
        self.assertEqual(result["facts"]["cough"]["state"],"present")
        self.assertNotIn("sore_throat",result["facts"])
        self.assertEqual(result["followup"]["symptom"],"sore_throat")
        confirmed=self.chat("Có nghen")
        self.assertEqual(confirmed["facts"]["sore_throat"]["state"],"present")

    def test_gemini_protocol_uses_header_and_validates_grounded_output(self):
        content = {"intent": "symptoms", "suggestions": [{"code": "fatigue", "state": "present", "evidence": "mệt"}]}
        response = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(content)}]}}]}
        with patch.dict(os.environ, CHAT_PROVIDER="gemini", ALLOW_CLOUD_CHAT="true"), \
                patch("providers._request_json", return_value=response) as call:
            result = providers.parse_message("Tôi mệt", [], None)
        self.assertEqual(result["provider"], "gemini")
        self.assertEqual(call.call_args.args[2]["x-goog-api-key"], "test-only")
        self.assertNotIn("test-only", call.call_args.args[0])
        self.assertIn("responseFormat", call.call_args.args[1]["generationConfig"])

    def test_lmstudio_only_sends_current_text_and_uses_a_loaded_model(self):
        model = "local-test"
        ready = {"models": [{"type": "llm", "loaded_instances": [{"id": model}]}]}
        item = {"code": "sore_throat"}
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(item)}}]}
        text = "Tôi ho, nuốt nước bọt thấy như dao cắt"
        with patch.dict(os.environ, CHAT_PROVIDER="lmstudio", LMSTUDIO_MODEL=model,
                        LMSTUDIO_BASE_URL="http://127.0.0.1:1234/v1"), \
                patch("providers._request_json", side_effect=[ready, reply]) as call:
            parsed = providers.parse_message(text, [{"role": "user", "content": "Lượt trước"}],
                                             {"text": "Câu hỏi trước"}, known=["cough"])
        self.assertEqual(parsed["suggestions"], [{**item, "state": "unknown", "evidence": "nuốt"}])
        self.assertEqual(parsed["provider"], "lmstudio")
        self.assertEqual(call.call_args_list[0].args[0], "http://127.0.0.1:1234/api/v1/models")
        body = call.call_args_list[1].args[1]
        self.assertEqual(body["model"], model)
        self.assertEqual(body["messages"][1]["content"], text)
        codes = body["response_format"]["json_schema"]["schema"]["properties"]["code"]["enum"]
        self.assertEqual(codes, ["none", "sore_throat"])

    def test_lmstudio_rejects_a_symptom_unrelated_to_the_report(self):
        model = "local-test"
        ready = {"models": [{"type": "llm", "loaded_instances": [{"id": model}]}]}
        item = {"code": "runny_nose"}
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(item)}}]}
        with patch.dict(os.environ, CHAT_PROVIDER="lmstudio", LMSTUDIO_MODEL=model,
                        LMSTUDIO_BASE_URL="http://127.0.0.1:1234/v1"), \
                patch("providers._request_json", side_effect=[ready, reply]) as call:
            parsed = providers.parse_message("Tôi thấy trong họng cứ cồm cộm", [], None)
        codes = call.call_args.args[1]["response_format"]["json_schema"]["schema"]["properties"]["code"]["enum"]
        self.assertNotIn("flank_pain", codes)
        self.assertEqual(parsed["reason"], "invalid_or_rejected_output")
        self.assertEqual(parsed["suggestions"], [])

    def test_lmstudio_does_not_cold_load_a_downloaded_model(self):
        available = {"models": [{"type": "llm", "key": "local-test", "loaded_instances": []}]}
        with patch.dict(os.environ, CHAT_PROVIDER="lmstudio", LMSTUDIO_MODEL="local-test",
                        LMSTUDIO_BASE_URL="http://127.0.0.1:1234/v1"), \
                patch("providers._request_json", return_value=available) as call:
            parsed = providers.parse_message("Tôi thấy trong họng cứ cồm cộm", [], None)
        self.assertEqual(parsed["reason"], "model_not_loaded")
        self.assertEqual(parsed["provider"], "knowledge_base")
        call.assert_called_once()

    def test_gemini_http_failure_stays_within_one_attempt(self):
        for status in (503, 400):
            providers._failures.clear()
            error = urllib.error.HTTPError("https://generativelanguage.googleapis.com/", status, "test", None, None)
            with patch.dict(os.environ, CHAT_PROVIDER="gemini", ALLOW_CLOUD_CHAT="true"), \
                    patch("providers._request_json", side_effect=error) as call:
                result = providers.parse_message("Tôi thấy trong họng cứ cồm cộm", [], None)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["attempts"][0]["http_status"], status)

    def test_cloud_outage_falls_back_and_key_is_not_exposed(self):
        with patch.dict(os.environ, CHAT_PROVIDER="gemini", ALLOW_CLOUD_CHAT="true"), \
                patch("providers._request_json", side_effect=OSError("offline")) as call:
            result = self.chat("Tôi thấy trong họng cứ cồm cộm")
        self.assertTrue(call.called)
        self.assertEqual(result["processing"]["response_provider"], "knowledge_base")
        self.assertEqual(result["results"], [])
        self.assertNotIn("test-only", json.dumps(result))
        self.assertNotIn("test-only", self.client.get("/api/providers/status").get_data(as_text=True))

    def test_parser_rejects_invented_quotes_and_diagnoses(self):
        payloads = [
            {"intent": "symptoms", "suggestions": [{"code": "cough", "state": "present", "evidence": "ho"}]},
            {"intent": "assessment", "suggestions": [], "disease": "COVID-19"},
        ]
        for payload in payloads:
            providers._failures.clear()
            with patch.dict(os.environ, CHAT_PROVIDER="gemini", ALLOW_CLOUD_CHAT="true"), \
                    patch("providers._complete_provider", return_value=payload):
                result = providers.parse_message("Tôi chỉ mệt", [], None)
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["suggestions"], [])


    def test_known_symptoms_and_same_day_guidance_skip_network(self):
        with patch.dict(os.environ, CHAT_PROVIDER="gemini", ALLOW_CLOUD_CHAT="true"), \
                patch("providers._request_json") as network:
            first = self.chat("Tôi 39 tuổi. Tôi tiểu buốt và tiểu nhiều")
            self.assertEqual(first["results"][0]["disease"], "uti")
            self.assertEqual(first["followup"]["symptom"], "fever")
            second = self.chat("Có, tôi sốt cao")
            self.assertEqual(second["processing"]["diagnosis"]["action"], "same_day")
            self.assertIsNone(second["followup"])
        network.assert_not_called()

    def test_long_chat_updates_groups_without_repeating_old_topic(self):
        first = "Đau rát họng, sổ mũi nhiều"
        self.chat(first)
        flu = self.chat("Tôi 32 tuổi. Tôi bị sốt cao và ho khan")
        self.assertIn("chưa phân biệt", flu["reply"])
        groups = self.chat("Tôi tiểu buốt và tiểu nhiều")
        self.assertEqual([(r["family"], r["severity"]) for r in groups["results"]],
                         [("urinary", "high"), ("respiratory", None)])
        question = self.chat("Cúm là gì?")
        self.assertEqual(question["results"], groups["results"])
        self.assertEqual(question["processing"]["diagnosis"]["action"], "same_day")
        covid = self.chat("Tôi bị COVID")
        self.assertIn("COVID", covid["reply"])
        self.assertEqual([r["family"] for r in covid["results"]], ["urinary", "respiratory"])
        self.assertEqual(covid["reported_conditions"][0]["state"], "reported")
        for message in ("Tôi bị khùng", "Tôi bị tâm thần", "Tui khó ngủ và mệt mỏi", "Hai tuần nay"):
            turn = self.chat(message)
            self.assertEqual(turn["conversation_intent"], "mental_health")
            self.assertNotIn("nhiễm khuẩn", turn["reply"].lower())
            self.assertIn("khám trong ngày", turn["reply"])
            self.assertEqual(turn["results"], covid["results"])
        self.assertNotIn("duration", self.client.get("/api/case").json["profile"])
        unknown = self.chat("Tui bị đau răng")
        self.assertEqual(unknown["conversation_intent"], "clarification")
        self.assertNotIn("nhiễm khuẩn", unknown["reply"].lower())
        changed = self.chat("Tui hết sốt rồi")
        self.assertEqual(changed["processing"]["diagnosis"]["action"], "guidance")
        self.assertEqual(changed["facts"]["high_fever"]["state"], "resolved")
        ended = self.chat("Tui hết tiểu buốt rồi")
        self.assertNotIn("uti", [r["disease"] for r in ended["results"]])
        saved = self.client.get("/api/case").json
        self.assertEqual(saved["results"], ended["results"])
        self.assertEqual(saved["reported_conditions"], ended["reported_conditions"])
        self.assertEqual(saved["messages"][0]["content"], first)

    def test_mental_health_risk_takes_priority_without_calling_model(self):
        self.chat("Tui tiểu buốt và sốt cao")
        with patch("providers._request_json") as network:
            for message in ("Tui không muốn tự tử", "Nếu tui muốn tự tử thì sao?", "Tui muốn chết cười"):
                self.assertFalse(self.chat(message)["urgent"])
            risk = self.chat("Tui đang nghĩ tới việc tự tử")
            self.assertTrue(risk["urgent"])
            self.assertIn("self_harm_risk", risk["safety"]["flags"])
            self.assertIn("cấp cứu", risk["reply"])
            self.assertEqual(risk["results"], [])
            self.assertTrue(self.chat("Tui cũng còn ho")["urgent"])
            self.assertTrue(self.chat("Chào")["urgent"])
        network.assert_not_called()

    def test_short_western_turns_keep_question_and_stay_local(self):
        with patch.dict(os.environ, CHAT_PROVIDER="gemini", ALLOW_CLOUD_CHAT="true"), \
                patch("providers._request_json") as network:
            first = self.chat("Tui đi tiểu thấy rát với đi tiểu hoài")
            self.assertEqual(first["followup"]["symptom"], "fever")
            for text, intent in (("Dạ", "acknowledgement"), ("Hỏi chi vậy?", "explanation"), ("Đỡ chút rồi", "progress")):
                result = self.chat(text)
                self.assertEqual(result["conversation_intent"], intent)
                self.assertEqual(result["pending_question"], first["followup"])
                self.assertEqual(result["facts"], first["facts"])
                self.assertIsNone(result["followup"])
            no_fever = self.chat("Dạ, hổng có nghen")
            self.assertEqual(no_fever["facts"]["fever"]["state"], "absent")
            self.assertIsNone(no_fever["pending_question"])
            self.assertIn("không có sốt", no_fever["reply"])
        network.assert_not_called()

    def test_slow_language_provider_returns_local_answer(self):
        import threading

        waiting, release, finished = threading.Event(), threading.Event(), threading.Event()

        def slow_provider(*args, **kwargs):
            waiting.set()
            release.wait(2)
            finished.set()
            raise OSError("simulated offline")

        with patch.dict(os.environ, CHAT_PROVIDER="gemini", ALLOW_CLOUD_CHAT="true"), \
                patch("providers._PARSE_TIMEOUT", .1), patch("providers._complete_provider", side_effect=slow_provider):
            try:
                result = self.chat("Tôi thấy trong họng cứ cồm cộm")
                self.assertTrue(waiting.is_set())
                self.assertFalse(finished.is_set())
                self.assertEqual(result["processing"]["understanding"]["reason"], "language_timeout")
                self.assertEqual(result["processing"]["response_provider"], "knowledge_base")
            finally:
                release.set()
                if waiting.is_set():
                    self.assertTrue(finished.wait(1))

    def test_original_offsets_and_linguistic_entities(self):
        message = "Tui đang ho và đau họng, có đọc chữ paracetamol."
        reply = self.chat(message)
        terms = {m["code"]: m for m in reply["language_entities"]}
        for code, literal in (("cough", "ho"), ("sore_throat", "đau họng"), ("paracetamol", "paracetamol")):
            start, end = terms[code]["span"]
            self.assertEqual(message[start:end], literal)
        self.assertNotIn("paracetamol", reply["facts"])

    def test_past_statement_cannot_erase_current_sign(self):
        self.chat("Tui đang ho.")
        past = self.chat("Hôm qua tui cũng có ho.")
        self.assertEqual(past["facts"]["cough"]["state"], "present")
        result = self.chat("Hôm qua có ho nhưng nay hết rồi.")
        self.assertEqual(result["facts"]["cough"]["state"], "resolved")

    def test_tfidf_candidate_requires_confirmation(self):
        result = self.chat("Tui thay dau hogn khi nuot.")
        self.assertNotIn("sore_throat", result["facts"])
        self.assertEqual(result["pending_question"]["symptom"], "sore_throat")
        self.assertEqual(self.chat("Có.")["facts"]["sore_throat"]["state"], "present")

    def test_invalid_requests_and_environment_loading(self):
        self.assertEqual(self.client.post("/api/chat",json={"message":None}).status_code,400)
        self.assertEqual(self.client.post("/api/chat",json={"message":"ho"},headers={"Origin":"https://example.invalid"}).status_code,403)
        path=Path(self.temp.name)/"sample.env"
        path.write_text('YAI_TEST_SETTING="from-file"\n','utf-8')
        with patch.dict(os.environ,YAI_TEST_SETTING="shell-value"):
            web.load_environment(path)
            self.assertEqual(os.environ["YAI_TEST_SETTING"],"shell-value")


if __name__=="__main__":
    unittest.main()
