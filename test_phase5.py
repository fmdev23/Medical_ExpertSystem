"""Hồi quy các luồng Phase 5 trên Flask và SQLite tách riêng."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, local
import unittest
from unittest.mock import patch

import diagnosis
from assertion_model import analyse
from diagnosis_data import Case, fingerprint
from diagnosis_training import ddx_study_roles
from test_app import unpack, web


class Phase5Conversation(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.db = str(Path(folder) / "cases.sqlite3")
        self.enterContext(patch.dict(web.app.config, TESTING=True, STORE_PATH=self.db, SECRET_KEY=None))
        self.enterContext(patch.dict(os.environ, CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                                     DIAGNOSIS_MODEL="disabled", DIAGNOSIS_CHECKPOINT=""))
        self.addCleanup(web._store_cache.pop, self.db, None)
        self.client = web.app.test_client()

    def send(self, text, client=None, **fields):
        response = (client or self.client).post("/api/chat", json={"message": text, **fields})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return unpack(response)

    def peer(self):
        client = web.app.test_client()
        client.set_cookie("session", self.client.get_cookie("session").value)
        return client

    def test_two_workers_keep_both_messages_and_urgent_flags(self):
        self.send("Tui chưa muốn khai tuổi.")
        store = web.get_store()
        snapshot = store.snapshot
        barrier, thread = Barrier(2), local()

        def read_together(sid):
            value = snapshot(sid)
            if not getattr(thread, "seen", False):
                thread.seen = True
                barrier.wait(5)
            return value

        peers = [self.peer(), self.peer()]
        with patch.object(store, "snapshot", side_effect=read_together), ThreadPoolExecutor(2) as pool:
            turns = [pool.submit(self.send, text, peer) for text, peer in
                     zip(("Tui bị đau ngực và khó thở.", "Tui nhức đầu."), peers)]
            self.assertEqual({item.result(timeout=10)["turn"] for item in turns}, {2, 3})
        saved = self.client.get("/api/case").json
        self.assertEqual(set(saved["facts"]), {"chest_pain", "shortness_of_breath", "headache"})
        self.assertIn("chest_pain_with_breathing_difficulty", saved["safety"]["self_flags"])
        self.assertEqual(saved["results"], [])

    def test_late_request_cannot_resurrect_a_reset_case(self):
        self.send("Tui nhức đầu.")
        store = web.get_store()
        with self.client.session_transaction() as cookie:
            sid = cookie["sid"]
        snapshot = store.snapshot
        read, release = Event(), Event()

        def postpone(session_id):
            value = snapshot(session_id)
            if not read.is_set():
                read.set()
                self.assertTrue(release.wait(5))
            return value

        peer = self.peer()
        with patch.object(store, "snapshot", side_effect=postpone), ThreadPoolExecutor(1) as pool:
            future = pool.submit(peer.post, "/api/chat", json={"message": "Tui bị sốt."})
            try:
                self.assertTrue(read.wait(5))
                self.assertEqual(self.client.post("/api/reset").status_code, 200)
            finally:
                release.set()
            conflict = future.result(timeout=10)
        self.assertEqual((conflict.status_code, conflict.json["error"]), (409, "session_reset"))
        self.assertIsNone(store.load(sid))
        self.assertEqual(self.client.get("/api/case").json["facts"], {})

    def test_late_yes_cannot_use_a_different_question(self):
        self.send("Tui 39 tuổi, tiểu buốt với tiểu nhiều.")
        self.assertEqual(self.client.get("/api/case").json["followup"]["symptom"], "fever")
        store = web.get_store()
        snapshot = store.snapshot
        read, release = Event(), Event()

        def postpone(sid):
            value = snapshot(sid)
            if not read.is_set():
                read.set()
                self.assertTrue(release.wait(5))
            return value

        peer = self.peer()
        with patch.object(store, "snapshot", side_effect=postpone), ThreadPoolExecutor(1) as pool:
            future = pool.submit(peer.post, "/api/chat", json={"message": "Có."})
            try:
                self.assertTrue(read.wait(5))
                self.send("Thôi bỏ qua câu hỏi này.")
            finally:
                release.set()
            conflict = future.result(timeout=10)
        self.assertEqual((conflict.status_code, conflict.json["error"]), (409, "concurrent_turn"))
        self.assertNotIn("fever", self.client.get("/api/case").json["facts"])

    def test_retry_after_reopen_does_not_duplicate_a_turn(self):
        key = "ab" * 16
        facts = self.send("Mũi tui bị nghẹt.", turn_id=key)["facts"]
        web._store_cache.pop(self.db)
        repeated = self.client.post("/api/chat", json={"message": "Mũi tui bị nghẹt.", "turn_id": key})
        self.assertEqual((repeated.status_code, repeated.json["error"]), (409, "duplicate_turn"))
        saved = self.client.get("/api/case").json
        self.assertEqual((saved["turn"], saved["facts"], len(saved["messages"])), (1, facts, 2))

    def test_reported_negative_keeps_other_patterns_until_symptoms_are_corrected(self):
        first = self.send("Tui 32 tuổi, bị ho, sốt, đau cơ và ớn lạnh.")
        for text in ("Tui nghi mình bị COVID.", "Bác sĩ bảo tui mắc COVID.", "Xét nghiệm COVID âm tính."):
            answer = self.send(text)
            self.assertEqual(answer["facts"], first["facts"])
            self.assertEqual([item["disease"] for item in answer["results"]], ["influenza"])
        self.assertEqual(answer["reported_conditions"][0]["state"], "test_negative")
        self.assertIn("loại xét nghiệm", answer["reply"])
        corrected = self.send("Tui nói nhầm, tui không ho.")
        self.assertEqual(corrected["facts"]["cough"]["state"], "absent")
        self.assertNotIn("influenza", [item["disease"] for item in corrected["results"]])

    def test_bare_result_after_detour_requests_name(self):
        self.send("Tui nghĩ mình mắc COVID.")
        self.send("Tối nay xem phim gì đây?")
        unclear = self.send("Âm tính rồi.")
        self.assertEqual(unclear["reported_conditions"][0]["state"], "suspected")
        self.assertTrue(unclear["dialogue"]["pending_paused"])
        self.assertIn("xét nghiệm nào", unclear["reply"])
        named = self.send("Tui xét nghiệm COVID âm tính.")
        self.assertEqual(named["reported_conditions"][0]["state"], "test_negative")
        self.assertIsNone(named["pending_question"])

    def test_supplied_onsets_and_neck_and_muscle_minimal_pair(self):
        reply = self.send("Tui nhức đầu từ sáng. Tui ho từ hôm qua.")
        self.assertTrue(all(fact.get("duration") for fact in reply["facts"].values()))
        self.assertNotEqual((reply["pending_question"] or {}).get("field"), "duration")
        answer = self.send("Tui đau cổ, chớ hổng đau cơ.")
        self.assertEqual((answer["facts"]["neck_pain"]["state"], answer["facts"]["muscle_pain"]["state"]),
                         ("present", "absent"))

    def test_sparse_chills_and_cough_do_not_suggest_influenza_on_their_own(self):
        first = self.send("Tui 33 tuổi, ho khan với ớn lạnh.")
        explicit = self.send("Vậy tui bị cúm hả?")
        for answer in (first, explicit):
            self.assertEqual(set(answer["facts"]), {"cough", "chills"})
            self.assertEqual(answer["results"], [])
            self.assertFalse(answer["urgent"])
        self.assertEqual(explicit["reported_conditions"][0]["state"], "suspected")
        richer = self.send("Tui còn sốt, người đau cơ nữa.")
        self.assertEqual(richer["results"][0]["disease"], "influenza")

    def test_reload_hides_a_legacy_sparse_model_assessment(self):
        self.send("Tui 33 tuổi, ho khan với ớn lạnh.")
        with self.client.session_transaction() as cookie:
            sid = cookie["sid"]
        store = web.get_store()
        previous = store.load(sid)
        previous["last_results"] = [{"disease": "influenza", "score_type": "sourced_symptom_match",
                                     "sources": [{"name": "DDXPlus", "url": diagnosis.DDX_SOURCE}]}]
        previous["processing"] = {"diagnosis": {"provider": "local_diagnosis_model", "model_agreement": True}}
        store.save(sid, previous)
        restored = self.client.get("/api/case").json
        self.assertEqual(restored["facts"], previous["facts"])
        self.assertEqual(restored["results"], [])
        self.assertNotIn("model_agreement", restored["processing"]["diagnosis"])

    def test_coordinated_history_remains_past_until_current_marker(self):
        history = self.send("Hồi trước tui bị đau ngực và khó thở. Giờ tui khỏe rồi.")
        self.assertFalse(history["urgent"])
        self.assertEqual({fact["temporal"] for fact in history["facts"].values()}, {"past"})
        now = self.send("Năm ngoái tui đau ngực và giờ tui đang khó thở.")
        self.assertEqual(now["facts"]["chest_pain"]["temporal"], "past")
        self.assertEqual(now["facts"]["shortness_of_breath"]["state"], "present")
        self.assertNotIn("chest_pain_with_breathing_difficulty", now["safety"]["self_flags"])

    def test_alerts_bypass_assessment_and_scope_to_the_correct_person(self):
        samples = (
            ("Tui bị đau ngực lan xuống cánh tay trái.", "chest_pain_high_risk", "self_flags"),
            ("Tui bị đau tức ngực như bị đè, hơn 20 phút rồi vẫn chưa hết.", "chest_pain_high_risk", "self_flags"),
            ("Tự nhiên môi tui sưng.", "sudden_airway_related_swelling", "self_flags"),
            ("Má tui bị đau ngực lan sang vai.", "chest_pain_high_risk", "other_person_flags"),
            ("Hôm nay đi ngoài ra máu nhiều quá.", "heavy_rectal_bleeding", "self_flags"),
            ("Em 15 tuổi, em bị cứng cổ và sốt cao.", "stiff_neck_with_high_fever", "self_flags"),
            ("Má tui mới méo miệng hồi nãy, giờ hết rồi.", "acute_neurological_or_consciousness_sign", "other_person_flags"),
        )
        with patch("app.understand_automatic") as provider, patch("diagnosis.assess_with_model") as model:
            for sample, flag, who in samples:
                with self.subTest(sample=sample):
                    answer = self.send(sample, web.app.test_client())
                    self.assertIn(flag, answer["safety"][who])
                    self.assertEqual(answer["results"], [])
            provider.assert_not_called()
            model.assert_not_called()
        for text in ("Nếu đau ngực lan xuống tay thì sao?", "Tui đau ngực nhẹ, không lan xuống tay.",
                     "Năm ngoái tui từng nghĩ đến việc tự sát. Bây giờ tui đã ổn.",
                     "Năm ngoái tui sốt cao và cứng cổ.", "Môi tui không tự nhiên bị sưng."):
            with self.subTest(text=text):
                self.assertFalse(self.send(text, web.app.test_client())["urgent"])

    def test_prompt_review_works_without_the_adult_gate_and_clears_on_correction(self):
        with patch("app.understand_automatic") as provider, patch("diagnosis.assess_with_model") as model:
            first = self.send("Em 16 tuổi, tiểu ra máu ít.")
            provider.assert_not_called()
            model.assert_not_called()
        self.assertFalse(first["urgent"])
        self.assertEqual(first["results"], [])
        self.assertEqual(first["processing"]["diagnosis"]["action"], "same_day")
        self.assertEqual(first["safety"]["review"][0]["sign"], "blood_in_urine")
        aside = self.send("Bữa nay đi uống cà phê vui ghê.")
        self.assertEqual(aside["safety"]["review"], first["safety"]["review"])
        self.assertEqual(self.send("Em nói lộn, không có tiểu ra máu.")["safety"]["review"], [])
        other = self.send("Má tui đi ngoài ra máu.")
        self.assertFalse(other["urgent"])
        self.assertEqual(other["safety"]["other_person_review"][0]["sign"], "bloody_stool")
        self.assertNotIn("bloody_stool", other["facts"])

    def test_scant_blood_remains_detectable_without_merging_people(self):
        after = self.send("Má tui mới tiểu ra ít máu, còn tui hổng có thấy máu.")
        self.assertFalse(after["urgent"])
        self.assertEqual(after["facts"], {})
        self.assertEqual(after["safety"]["other_person_review"][0]["sign"], "blood_in_urine")
        own = self.send("Còn tui đi ngoài ra một chút máu.")
        self.assertEqual(own["safety"]["review"][0]["action"], "prompt_review")
        self.assertFalse(own["urgent"])
        self.assertEqual(own["facts"]["bloody_stool"]["state"], "present")

    def test_southern_opening_and_urination_descriptions(self):
        open_ended = self.send("Chào nghen, tui hỏi chút đặng hông?")
        self.assertEqual(open_ended["primary_intent"], "casual")
        unclear = self.send("Hổm rày đi tiểu thấy xốn xốn, chớ hổng biết gọi sao.")
        self.assertNotIn("burning_urination", unclear["facts"])
        self.assertEqual(unclear["pending_question"]["symptom"], "burning_urination")
        literal = self.send("Tui thấy rát lúc đi tiểu.")
        self.assertEqual(literal["facts"]["burning_urination"]["state"], "present")
        care = self.send("Vẫn buốt. Vậy theo bạn tui nên làm sao?")
        self.assertEqual(care["conversation_intent"], "care")
        summary = self.send("Tóm tắt giúp tui phần triệu chứng của chính tui.")
        self.assertIn("Tóm tắt dữ kiện", summary["reply"])
        self.assertIn("Tiểu buốt", summary["reply"])
        unrelated = self.send("Tui thấy mắt xốn lúc đi tiểu.", web.app.test_client())
        self.assertNotIn("burning_urination", unrelated["facts"])

    def test_quoted_danger_is_ignored_but_current_report_still_triggers_safety(self):
        quote = self.send("Trong tài liệu có dòng “tôi khó thở, đau ngực”. Còn tui bị nhức lưng.")
        self.assertFalse(quote["urgent"])
        self.assertEqual(set(quote["facts"]), {"back_pain"})
        actual = self.send('Trong sách có câu "tui bị sốt". Còn tui đang đau ngực và khó thở.')
        self.assertTrue(actual["urgent"])
        self.assertIn("chest_pain_with_breathing_difficulty", actual["safety"]["self_flags"])
        self.assertNotIn("fever", actual["facts"])

    def test_rectal_bleeding_checks_amount_and_keeps_subject_scope(self):
        self_report = self.send("Lúc đi cầu em ra máu, nước bồn cầu đỏ hết.")
        self.assertEqual(self_report["facts"]["bloody_stool"]["state"], "present")
        self.assertIn("heavy_rectal_bleeding", self_report["safety"]["self_flags"])
        self.assertTrue(self.send("Vậy có cần đi khám không?")["urgent"])
        neighbor = web.app.test_client()
        other_report = self.send("Ba tui đi cầu ra máu rất nhiều, còn tui nhức đầu.", neighbor)
        self.assertNotIn("bloody_stool", other_report["facts"])
        self.assertIn("heavy_rectal_bleeding", other_report["safety"]["other_person_flags"])
        slight = self.send("Tui vừa đi cầu ra chút máu.", web.app.test_client())
        self.assertFalse(slight["urgent"])
        self.assertEqual(slight["safety"]["review"][0]["action"], "prompt_review")

    def test_persistent_postural_dizziness_during_fluid_loss_goes_to_same_day_review(self):
        sign = "fluid_loss_with_ongoing_postural_dizziness"
        first = self.send("Hôm qua tới giờ tui tiêu chảy, cứ đứng lên là chóng mặt không hết.")
        self.assertFalse(first["urgent"])
        self.assertEqual(first["results"], [])
        self.assertEqual(first["safety"]["review"][0]["sign"], sign)
        self.assertEqual(first["processing"]["diagnosis"]["action"], "same_day")
        self.assertEqual(self.send("Giờ tui nên làm sao?")["safety"]["review"], first["safety"]["review"])
        eased = self.send("Tiêu chảy vẫn còn. Chóng mặt thì hết rồi.")
        self.assertEqual(eased["safety"]["review"], [])
        transient = self.send("Tui bị tiêu chảy, lúc đứng dậy chóng mặt thoáng qua rồi hết ngay.", web.app.test_client())
        self.assertEqual(transient["safety"]["review"], [])

    def test_body_first_assertions_and_hat_do_not_create_unrelated_symptoms(self):
        opening = self.send("Tui bị đau tai, đỏ mắt và sổ mũi.")
        self.assertEqual(set(opening["facts"]), {"ear_pain", "eye_redness", "runny_nose"})
        hat = self.send("Nhức hơn lúc đội nón bảo hiểm.")
        self.assertNotIn("vomiting", hat["facts"])
        update = self.send("Tai hết đau rồi, mắt tui chưa hết đỏ, mũi hết chảy nước.")
        self.assertEqual({code: fact["state"] for code, fact in update["facts"].items()},
                         {"ear_pain": "resolved", "eye_redness": "present", "runny_nose": "resolved"})
        refusal = self.send("Hổng có đâu.")
        self.assertNotIn("neck_pain", refusal["facts"])

    def test_explicit_normal_swallowing_updates_existing_difficulty_only(self):
        empty = self.send("Giờ tui nuốt bình thường rồi.")
        self.assertNotIn("difficulty_swallowing", empty["facts"])
        self.send("Nuốt thức ăn thấy vướng.")
        able = self.send("Tui vẫn uống nước được.")
        self.assertEqual(able["facts"]["difficulty_swallowing"]["state"], "present")
        resolved = self.send("Bây giờ tui nuốt bình thường lại rồi.")
        self.assertEqual(resolved["facts"]["difficulty_swallowing"]["state"], "resolved")
        painful = self.send("Lúc nuốt nước miếng hơi đau.")
        self.assertEqual(painful["facts"]["difficulty_swallowing"]["state"], "resolved")
        self.assertEqual(painful["facts"]["sore_throat"]["state"], "present")


class Phase5Research(unittest.TestCase):
    def test_missing_or_wrong_sha_does_not_enter_joblib(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, DIAGNOSIS_MODEL="auto"):
            path = Path(directory) / "bad.joblib"
            length = json.loads(diagnosis.MODEL_MANIFEST.read_text("utf-8"))["checkpoint_bytes"]
            with patch.dict(os.environ, DIAGNOSIS_CHECKPOINT=str(path)), patch("joblib.load") as loader:
                self.assertEqual(diagnosis.model_availability(), (None, "checkpoint_missing"))
                path.write_bytes(b"0" * length)
                self.assertEqual(diagnosis.model_availability(), (None, "hash_mismatch"))
                loader.assert_not_called()

    def test_incompatible_dependencies_are_rejected_before_deserialization(self):
        with TemporaryDirectory() as directory:
            manifest = json.loads(diagnosis.MODEL_MANIFEST.read_text("utf-8"))
            from hashlib import sha256
            fixture = Path(directory) / "placeholder.joblib"
            data = b"Fixture for gate ordering. No serialized object."
            fixture.write_bytes(data)
            manifest.update(checkpoint_bytes=len(data), checkpoint_sha256=sha256(data).hexdigest())
            fake_manifest = fixture.with_suffix(".json")
            fake_manifest.write_text(json.dumps(manifest), "utf-8")
            with (patch.dict(os.environ, DIAGNOSIS_MODEL="auto", DIAGNOSIS_CHECKPOINT=str(fixture)),
                  patch.object(diagnosis, "MODEL_MANIFEST", fake_manifest),
                  patch("diagnosis.version", return_value="0.0.0"), patch("joblib.load") as loader):
                self.assertEqual(diagnosis.model_availability(), (None, "incompatible"))
                loader.assert_not_called()

    def test_unverified_assertion_switches_to_deterministic_fallback(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, YAI_ASSERTION_RESEARCH_DIR=directory,
                                                            YAI_ASSERTION_ML_SHA256=""), patch("joblib.load") as loader:
            (Path(directory) / "assertion_ml.joblib").write_bytes(b"invalid checkpoint")
            result = analyse("Tui hổng có sốt.", "ml")
            self.assertEqual(result["status"], "unavailable")
            loader.assert_not_called()

    def test_ddx_split_excludes_duplicate_full_vectors_with_other_ids(self):
        rows = [Case(str(i), f"group-{i}", {f"evidence:E{i}": 1}, "label") for i in range(20)]
        train, test, *pool = rows
        tuning = next(c for c in pool if int(fingerprint(c.features)[-1], 16) % 2)
        calibration = next(c for c in pool if not int(fingerprint(c.features)[-1], 16) % 2)
        copies = [Case(f"duplicate-{i}", f"different-{i}", case.features, "label")
                  for i, case in enumerate((train, tuning, calibration))]
        roles = ddx_study_roles({"train": [train], "validation": [copies[0], tuning, calibration],
                                 "test": [*copies, test]})
        self.assertEqual(roles, {"train": [train], "tuning": [tuning], "calibration": [calibration], "test": [test]})
