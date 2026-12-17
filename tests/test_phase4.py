"""Đối chứng cho Phase 4 trên các đường chạy của dự án."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import diagnosis
from diagnosis_data import Case, Dataset, fingerprint
from diagnosis_training import run_ddx
from scripts.benchmark_phase4 import project
from scripts.evaluate_phase2_1_1 import observations


class Phase4Tests(unittest.TestCase):
    def test_enforce_rejects_empty_split_before_export(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "empty.jsonl"
            process = subprocess.run([sys.executable, "-B", "-m", "scripts.evaluate_phase3",
                                      "--data", "data/phase3_followup_turns.jsonl", "--split", "holdout",
                                      "--enforce", "--browser-suite", str(destination)],
                                     capture_output=True, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"))
            self.assertEqual(process.returncode, 2)
            self.assertIn("không có lượt", process.stderr)
            self.assertFalse(destination.exists())

    def test_projection_does_not_fill_absent_features(self):
        case = Case("test:5", "group", {"symptom:cough": 1, "evidence:E0": 1}, "label",
                    {"symptom:cough": 1}, {"symptom:cough": 1})
        self.assertEqual(project(case, "symptom:cough", "opening", "E0"), {})
        self.assertEqual(project(case, "symptom:cough", "opening", "E1"), {"symptom:cough": 1})
        self.assertIsNone(project(case, "symptom:cough", "opening", "E2"))
        self.assertEqual(project(case, None, "random", "ED"), case.features)

    def test_future_export_does_not_choose_labels_on_test(self):
        rows = [Case(str(i), f"group-{i}", {f"evidence:E{i}": 1}, "Bronchitis", {}, {}) for i in range(20)]
        train, test, *available = rows
        tuning = next(row for row in available if int(fingerprint(row.features)[-1], 16) % 2)
        calibration = next(row for row in available if not int(fingerprint(row.features)[-1], 16) % 2)
        dataset = Dataset("ddxplus", {"train": [train], "validation": [tuning, calibration], "test": [test]},
                          {"mapped_symptoms": ["cough"], "source": "fixture"})
        model = type("Model", (), {"classes_": ["Bronchitis"]})()
        rule = {"margin": .2}
        with (patch("diagnosis_training.choose_variant", return_value=(
                  model, {"macro_f1": 1.0, "parameters": {}}, [{"fit_seconds": 0}])) as choose,
              patch("diagnosis_training.evaluate_ddx", return_value={}),
              patch("diagnosis_training.dummy_predictions", return_value=np.asarray(["Bronchitis"])),
              patch("diagnosis_training.rules_baseline", return_value=None),
              patch("diagnosis_training.select_demo_policy", return_value={"Bronchitis": rule, "Viral pharyngitis": rule}) as select,
              patch("diagnosis_training.evaluate_policy", return_value={
                  "per_label": {"Bronchitis": {"shown": 25, "accuracy_when_shown": 0}}})):
            _, bundle = run_ddx(dataset, {"nb": None})
        choose.assert_called_once_with(None, [train], [tuning], augment=True)
        select.assert_called_once_with(model, [calibration])
        self.assertEqual(bundle["policy"], {"Bronchitis": rule})

    def test_missing_and_corrupt_checkpoint_keep_rule_result(self):
        rows = [{"id": "reflux", "turns": [{"text": "Tui 35 tuổi. Bữa nay ợ chua với ho, còn đau bụng."}]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.joblib"
            with patch.object(diagnosis, "ARTIFACT", path):
                for corrupt in (False, True):
                    with self.subTest(corrupt=corrupt):
                        if corrupt:
                            path.write_bytes(b"not a checkpoint")
                        record = next(observations(rows, model="auto"))
                        answer = record["answer"]
                        self.assertEqual(answer["processing"]["diagnosis"]["provider"], "knowledge_base")
                        self.assertEqual(answer["results"][0]["disease"], "gerd")
                        self.assertEqual(answer["facts"], record["saved"]["facts"])
