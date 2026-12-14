"""Serve the Y-AI demo and select Chrome inputs from the released datasets."""
import argparse
import json
import os
import random
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from diagnosis_data import DDX_SPLITS, DEMO_LABELS, ROOT, SEED, ddx_archive, ddx_rows, load_dataset, sha256_file
from nlp import SYMPTOM_DISPLAY


DIABETES_SIGNS = (
    ("polyuria", "frequent_urination", "tiểu nhiều"),
    ("sudden weight loss", "weight_loss", "sụt cân đột ngột"),
    ("weakness", "fatigue", "yếu người"),
    ("polyphagia", "excessive_hunger", "đói nhiều"),
    ("visual blurring", "blurred_vision", "mờ mắt"),
    ("itching", "itching", "ngứa da"),
    ("obesity", "obesity", "béo phì"),
)
ACUTE_SIGNS = (
    ("nausea", "nausea", "buồn nôn"),
    ("lumbar_pain", "back_pain", "đau thắt lưng"),
    ("micturition_pains", "burning_urination", "tiểu buốt"),
)


def ddx_signs(case):
    return [key.removeprefix("symptom:") for key in sorted(case.dialogue)]


def expected_warning(signs):
    signs = set(signs)
    return ("blood_in_sputum" in signs or
            ("chest_pain" in signs and bool(signs & {"shortness_of_breath", "sweating"})))


def sample_ddx_cases(candidates, rng):
    chosen = []
    for label in DEMO_LABELS:
        eligible = [case for case in candidates if case.label == label]
        chosen.extend(rng.sample(eligible, 5))
    outside = [case for case in candidates if case.label not in DEMO_LABELS]
    chosen.extend(rng.sample(outside, 5))
    chosen_ids = {case.row_id for case in chosen}
    warning = rng.choice([case for case in outside if case.row_id not in chosen_ids
                          and expected_warning(ddx_signs(case))])
    return [*chosen, warning]


def ddx_inputs(dataset, rng, *, all_rows=False):
    candidates = [case for case in dataset.splits["test"] if case.dialogue]
    chosen = candidates if all_rows else sample_ddx_cases(candidates, rng)
    multi_turn = max((case for case in chosen if not expected_warning(ddx_signs(case))),
                     key=lambda case: len(case.dialogue))
    for case in chosen:
        signs = ddx_signs(case)
        groups = [signs[:2], signs[2:]] if case is multi_turn and len(signs) > 2 else [signs]
        yield {
            "dataset": dataset.id, "row_id": case.row_id, "group_sha256": case.group,
            "source_label": case.label, "symptoms": {code: "present" for code in signs},
            "expected_model_disease": DEMO_LABELS.get(case.label, [None])[0],
            "expect_warning": expected_warning(signs),
            "messages": [" ".join(f"Tôi bị {SYMPTOM_DISPLAY[code].split(' / ')[0].lower()}."
                                  for code in group) for group in groups],
        }


def sample_tabular_cases(cases, per_label, rng):
    selected_groups = set()
    selected = []
    for label in sorted({case.label for case in cases}):
        candidates = [case for case in cases if case.label == label]
        rng.shuffle(candidates)
        remaining = per_label
        for case in candidates:
            if case.group in selected_groups:
                continue
            selected_groups.add(case.group)
            selected.append(case)
            remaining -= 1
            if remaining == 0:
                break
        if remaining:
            raise ValueError(f"Insufficient distinct groups for label {label}")
    return selected


def tabular_inputs(dataset, rng, *, all_rows=False):
    cases = dataset.splits["all"]
    diabetes = dataset.id == "early_diabetes"
    columns = DIABETES_SIGNS if diabetes else ACUTE_SIGNS
    selected = cases if all_rows else sample_tabular_cases(cases, 9 if diabetes else 3, rng)
    for case in selected:
        features = case.features
        if diabetes:
            age = sum(key.startswith("age_at_least_") for key in features) - 1
            sex = features["gender"]
            words = [f"Tôi {age} tuổi. Tôi là {'nam' if sex == 'male' else 'nữ'}."]
            profile = {"age": age, "sex": sex}
        else:
            tenths = 349 + sum(key.startswith("temperature_tenths_at_least_") for key in features)
            words = [f"Nhiệt độ đo được là {tenths // 10},{tenths % 10} độ C."]
            profile = {"temperature_c": tenths / 10}
        signs = {}
        source_fields = {}
        for field, code, phrase in columns:
            value = features[field]
            source_fields[field] = value
            signs[code] = "present" if value == "yes" else "absent"
            words.append(f"Tôi {'bị' if value == 'yes' else 'không bị'} {phrase}.")
        yield {
            "dataset": dataset.id, "row_id": case.row_id, "group_sha256": case.group,
            "source_label": case.label, "source_fields": source_fields,
            "symptoms": signs, "profile": profile, "messages": [" ".join(words)],
        }


def attach_source_ages(cases):
    """Join by official test CSV row number; age remains outside the disease features."""
    by_id = {case["row_id"]: case for case in cases}
    with zipfile.ZipFile(ddx_archive()) as archive, ddx_rows(archive, DDX_SPLITS["test"]) as rows:
        for number, row in enumerate(rows, 1):
            case = by_id.pop(f"test:{number}", None)
            if case is not None:
                if row["PATHOLOGY"] != case["source_label"]:
                    raise ValueError(f"Source label mismatch on test:{number}")
                age = int(row["AGE"])
                case["profile"] = {"age": age}
                case["messages"][0] = f"Tôi {age} tuổi. " + case["messages"][0]
    if by_id:
        raise ValueError("Missing source age")


def serve(run_dir, *, all_rows=False, dialogues_only=False, dialogue_split="all", source_age=False, training_dir=None):
    import diagnosis
    import knowledge_base
    from werkzeug.serving import make_server

    rng = random.Random(SEED)
    datasets, cases, coverage = {}, [], {}
    if not dialogues_only:
        datasets = {name: load_dataset(name) for name in ("ddxplus", "early_diabetes", "acute_inflammations")}
        cases.extend(ddx_inputs(datasets["ddxplus"], rng, all_rows=all_rows))
        if source_age:
            attach_source_ages(cases)
        for name in ("early_diabetes", "acute_inflammations"):
            cases.extend(tabular_inputs(datasets[name], rng, all_rows=all_rows))
        ddx_test = datasets["ddxplus"].splits["test"]
        coverage = {
            "ddxplus": {"test_rows": len(ddx_test),
                        "rows_without_mapped_input": sum(not case.dialogue for case in ddx_test)},
            **{name: {"test_rows": len(datasets[name].splits["all"]), "rows_without_mapped_input": 0}
               for name in ("early_diabetes", "acute_inflammations")},
        }
    from scripts.evaluate_dialogue import load_scenarios

    dialogues = load_scenarios(dialogue_split)[1] if all_rows or dialogues_only else []

    training_dir = training_dir or run_dir
    diagnosis.ARTIFACT = training_dir / "ddxplus_best.joblib"
    knowledge_base.MEDQUAD_REFERENCES = training_dir / "extensions/medquad_references.json"
    report_path = training_dir / "experiments.json"
    report = json.loads(report_path.read_text("utf-8-sig"))
    for name, dataset in datasets.items():
        if dataset.audit["input_sha256"] != report["datasets"][name]["audit"]["input_sha256"]:
            raise ValueError(f"Browser inputs differ from training inputs: {name}")
    model = diagnosis.local_model()
    if model is None or model["run_id"] != report["datasets"]["ddxplus"]["run_id"]:
        raise ValueError("Expected the fitted DDXPlus artifact from this run")

    temp_root = ROOT / ".run-tmp"
    temp_root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="chrome-source-", dir=temp_root) as directory:
        os.environ.update(CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false",
                          APP_ENV="development", YAI_STORE_PATH=str(Path(directory) / "sessions.sqlite3"))
        from app import app

        if all_rows or dialogues_only:
            # Only the isolated bulk test server is exempt from the per-IP chat quota.
            app.testing = True
        with make_server("127.0.0.1", 0, app, threaded=True) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                print(json.dumps({
                    "base_url": f"http://127.0.0.1:{server.server_port}",
                    "seed": SEED, "cases": cases, "dialogues": dialogues, "coverage": coverage,
                    "flask_testing": app.testing,
                    "inputs_sha256": {name: dataset.audit["input_sha256"] for name, dataset in datasets.items()},
                    "training_report_sha256": sha256_file(report_path),
                    "model_sha256": sha256_file(diagnosis.ARTIFACT),
                    "model": model["model"], "enabled_pathologies": sorted(model["policy"]),
                    "launcher_sha256": sha256_file(Path(__file__)),
                    "web_code_sha256": {name: sha256_file(ROOT / name) for name in (
                     "app.py", "chatbot.py", "intent_router.py", "diagnosis.py", "nlp.py", "conversation.py", "safety.py", "storage.py",
                     "nlp_text.py", "medical_entities.py", "symptom_ranking.py", "assertion_model.py",
                        "templates/index.html", "static/app.js", "static/style.css", "static/yai-refresh.css",
                    )},
                }, ensure_ascii=False), flush=True)
                sys.stdin.read()
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--training-dir", type=Path, help="Reuse an existing training report and approved checkpoint")
    parser.add_argument("--source-age", action="store_true", help="Include the AGE column of each submitted DDXPlus record")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--all", action="store_true", help="Send every eligible source row and existing dialogue")
    scope.add_argument("--dialogues-only", action="store_true", help="Replay the existing dialogue scenarios")
    scope.add_argument("--nlp-v2", action="store_true", help="Replay NLP v2 dialogue regressions")
    scope.add_argument("--nlp-v3", action="store_true", help="Replay NLP v3 development regressions")
    args = parser.parse_args()
    os.environ["DIAGNOSIS_MODEL"] = "auto"
    dialogue_split = "nlp_v3" if args.nlp_v3 else "nlp_v2" if args.nlp_v2 else "all"
    serve(args.run_dir.resolve(), all_rows=args.all, dialogues_only=args.dialogues_only or args.nlp_v2 or args.nlp_v3,
          dialogue_split=dialogue_split, source_age=args.source_age,
          training_dir=args.training_dir.resolve() if args.training_dir else None)
