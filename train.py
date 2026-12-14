"""Train the independent plan C models and evaluate the language and retrieval studies."""
import argparse
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path
from assertion_model import analyse, experiment_summary, train_assertion


def check_setup():
    """Read-only preparation check. File presence is not dataset validation."""
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "data/datasets.json").read_text("utf-8"))
    packages = []
    for line in (root / "requirements.txt").read_text("utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, expected = line.strip().split("==", 1)
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        packages.append({"name": name, "expected": expected,
                         "installed": installed, "matches": installed == expected})
    models = []
    for item in manifest["models"]:
        module, name = item["estimator"].rsplit(".", 1)
        try:
            estimator = getattr(importlib.import_module(module), name)
            available = hasattr(estimator, "fit") and hasattr(estimator, "predict")
            error = None
        except Exception as exc:
            available, error = False, type(exc).__name__
        models.append({"id": item["id"], "available": available, "error": error})
    from diagnosis_data import source_paths

    datasets = []
    for item in manifest["datasets"]:
        try:
            required = source_paths(item["id"])
        except FileNotFoundError:
            required = []
        locations = [str(path.relative_to(root)) for path in required if path.is_file()]
        datasets.append({"id": item["id"], "role": item["role"],
                         "local_files": locations,
                         "minimum_expected_files": item["minimum_expected_files"],
                         "files_present": bool(required) and len(locations) == len(required),
                         "license_status": item["license_status"],
                         "content_validation": "checked_on_training"})
    software_ready = all(p["matches"] for p in packages) and all(m["available"] for m in models)
    report = root / "artifacts/experiments.json"
    completed = {}
    if report.is_file():
        saved = json.loads(report.read_text("utf-8"))
        for dataset_id, details in saved.get("datasets", {}).items():
            completed[dataset_id] = {row["model"] for row in details.get("models", [])}
    experiment_matrix = [{"dataset": dataset["id"], "model": model["id"],
                          "training_status": "evaluated" if model["id"] in completed.get(dataset["id"], set()) else "pending"}
                         for dataset in datasets for model in models]
    return {"stage": "experiments_evaluated" if completed else "implementation", "python": sys.version.split()[0],
            "software_ready": software_ready, "packages": packages, "models": models,
            "datasets": datasets,
            "academic_requirements": manifest["academic_requirements"],
            "experiment_matrix": experiment_matrix,
            "planned_model_dataset_combinations": len(experiment_matrix),
            "diagnosis_training_implemented": True,
            "ready_to_train_diagnosis": software_ready and all(item["files_present"] for item in datasets),
            "note": "File presence is checked here. Input checksums and content are validated before training."}


def evaluate_vietnamese():
    from nlp import extract_symptoms_with_context

    path = Path(__file__).parent / "data/diagnosis_vi_cases.json"
    suite = json.loads(path.read_text("utf-8"))
    fields = {"confirmed": "present", "denied": "absent", "resolved": "resolved", "unknown": "unknown"}
    total = true_positive = false_positive = false_negative = 0
    errors = []
    for group in suite["groups"]:
        expected = set(group["expected"].items())
        for text in group["utterances"]:
            total += 1
            extraction = extract_symptoms_with_context(text)
            predicted = {(code, state) for field, state in fields.items() for code in extraction[field]}
            true_positive += len(expected & predicted)
            false_positive += len(predicted - expected)
            false_negative += len(expected - predicted)
            if expected != predicted:
                errors.append({"group": group["id"], "text": text, "expected": group["expected"],
                               "predicted": dict(sorted(predicted))})
    return {"scope": suite["origin"], "groups": len(suite["groups"]), "utterances": total,
            "exact_matches": total - len(errors),
            "symptom_state_micro_f1": 2 * true_positive / (2 * true_positive + false_positive + false_negative),
            "errors": errors}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",choices=["ml","mlp","all"],default="all")
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--evaluate",action="store_true")
    action.add_argument("--results",action="store_true")
    action.add_argument("--check-setup",action="store_true",help="Check preparation without training or network calls")
    action.add_argument("--train-diagnosis", action="store_true", help="Validate sources, fit and score the plan C matrix")
    action.add_argument("--train-extensions", action="store_true", help="Run VietMed-NER, MedQuAD and ViBioMIR studies")
    action.add_argument("--train-all", action="store_true", help="Run the plan C matrix and extension studies")
    action.add_argument("--ner-text", help="Inspect spans predicted by the trained VietMed-NER model")
    action.add_argument("--evaluate-vi", action="store_true", help="Evaluate the fixed Vietnamese symptom-state examples")
    parser.add_argument("--output-dir", type=Path, help="Directory for the selected training run or NER artifact")
    args=parser.parse_args()
    if args.output_dir is not None and (args.evaluate or args.results or args.check_setup or args.evaluate_vi):
        parser.error("--output-dir is for training or --ner-text")
    if args.check_setup:
        print(json.dumps(check_setup(),ensure_ascii=False,indent=2))
    elif args.evaluate_vi:
        print(json.dumps(evaluate_vietnamese(), ensure_ascii=False, indent=2))
    elif args.train_diagnosis or args.train_all:
        from diagnosis_training import RESEARCH_ARTIFACTS, run_study

        output_dir = args.output_dir or RESEARCH_ARTIFACTS
        study = run_study(output_dir)
        summary = {"completed_combinations": study["completed_combinations"],
                   "selected_models": {name: data["selected_model"] for name, data in study["datasets"].items()},
                   "report": str((output_dir / "experiments.json").resolve())}
        if args.train_all:
            from extension_training import run_extensions

            run_extensions(output_dir / "extensions")
            summary["extension_report"] = str((output_dir / "extensions/extensions.json").resolve())
        print(json.dumps(summary, indent=2))
    elif args.train_extensions:
        from extension_training import EXTENSIONS, run_extensions

        output_dir = args.output_dir or EXTENSIONS
        run_extensions(output_dir)
        print(json.dumps({"extension_report": str((output_dir / "extensions.json").resolve())}, indent=2))
    elif args.ner_text is not None:
        from extension_training import EXTENSIONS, inspect_entities

        print(json.dumps(inspect_entities(args.ner_text, args.output_dir or EXTENSIONS), ensure_ascii=False, indent=2))
    elif args.results:
        print(json.dumps(experiment_summary(),ensure_ascii=False,indent=2))
    else:
        for method in (["ml","mlp"] if args.method=="all" else [args.method]):
            if args.evaluate:
                path=Path(__file__).parent/"data/assertion_challenge.jsonl"
                rows=[json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
                predictions=[analyse(row["text"],method) for row in rows]
                result={"method":method,"cases":len(rows),
                        "correct_cases":sum(prediction.get("labels")==row["labels"] for prediction,row in zip(predictions,rows)),
                        "scope":"authored_synthetic_language_cases_not_clinical_validation"}
            else:
                report=train_assertion(method, output_dir=args.output_dir)
                result={key:report[key] for key in ["method","scope","split_counts","test","warnings",
                                                    "artifact_path","artifact_sha256"]}
            print(json.dumps(result,ensure_ascii=False,indent=2))
