"""Đo parser và hội thoại qua Flask với dữ liệu phân vai và khóa SHA-256."""
import argparse
from collections import Counter
from hashlib import file_digest
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_loader
import json
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
BASE_MODULES = frozenset("""
    app assertion_model chatbot conversation diagnosis diagnosis_data diagnosis_training engine
    extension_training knowledge_base medical_entities nlp nlp_text providers rules_vie safety
    storage symptom_ranking test_app
""".split())


class BaselineSource(MetaPathFinder, Loader):
    """Nạp mã Python tại commit local. Dữ liệu và checkpoint vẫn dùng workspace này."""

    def __init__(self, commit):
        self.commit = subprocess.check_output(["git", "rev-parse", "--verify", commit + "^{commit}"],
                                              cwd=ROOT, text=True).strip()
        names = [module + ".py" for module in sorted(BASE_MODULES)]
        data = subprocess.check_output(["git", "archive", "--format=zip", self.commit, *names], cwd=ROOT)
        with ZipFile(BytesIO(data)) as snapshot:
            self.sources = {name: snapshot.read(name) for name in names}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in BASE_MODULES:
            return spec_from_loader(fullname, self, origin=str(ROOT / (fullname + ".py")))
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__ + ".py"
        module.__file__ = str(ROOT / name)
        exec(compile(self.sources[name], module.__file__, "exec"), module.__dict__)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_freeze(path, output=None):
    record = json.loads(path.read_text("utf-8-sig"))
    if not record.get("files"):
        raise ValueError("Biên bản thiếu hash của phiên bản khóa")
    for name, expected in record["files"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Hash phiên bản khóa đã thay đổi: {name}")
    if output and output.exists():
        raise FileExistsError(output)
    return digest(path)


def gold_entities(row):
    for entity in row["mentions"]:
        matches = list(re.finditer(re.escape(entity["surface"]), row["text"]))
        index = entity.get("occurrence", 1) - 1
        if not 0 <= index < len(matches):
            raise ValueError(f"Span của {row['id']} không khớp văn bản")
        yield {**entity, "span": matches[index].span()}


def counts_metric(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f1=2 * tp / max(1, 2 * tp + fp + fn))


class Classification:
    def __init__(self):
        self.matrix = Counter()

    def add(self, expected, observed):
        for key in expected.keys() | observed.keys():
            self.matrix[expected.get(key, "missing"), observed.get(key, "missing")] += 1

    def report(self):
        labels = sorted({label for pair in self.matrix for label in pair} - {"missing"})
        per_class = {}
        for label in labels:
            per_class[label] = counts_metric(self.matrix[label, label],
                sum(self.matrix[other, label] for other in (*labels, "missing") if other != label),
                sum(self.matrix[label, other] for other in (*labels, "missing") if other != label))
        total = sum(self.matrix.values())
        totals = [sum(row[k] for row in per_class.values()) for k in ("tp", "fp", "fn")]
        return {"total": total, "accuracy": sum(self.matrix[k, k] for k in labels) / total if total else None,
                "macro_f1": sum(row["f1"] for row in per_class.values()) / len(labels) if labels else None,
                "micro": counts_metric(*totals), "per_class": per_class,
                "confusion": [{"expected": a, "observed": b, "count": n} for (a, b), n in sorted(self.matrix.items())]}


def states(reply):
    return {code: fact["state"] for code, fact in reply.get("facts", {}).items()}


def observe(suite, model):
    started = perf_counter()
    from app import app
    from diagnosis import local_model
    from test_app import unpack
    from scripts.benchmark_nlp_v2 import peak_rss
    import numpy as np

    checkpoint = local_model()
    initialize_ms = 1000 * (perf_counter() - started)
    classifiers = {k: Classification() for k in ("symptom", "assertion", "experiencer", "temporal", "severity")}
    spans, safety, groups = Counter(), Counter(), {}
    milliseconds, cases, dialogues = [], [], []
    before_cpu = process_time()
    with TemporaryDirectory(prefix="yai-phase2-") as tmp:
        app.config.update(TESTING=True, STORE_PATH=str(Path(tmp) / "evaluation.sqlite3"))

        def exchange(client, row):
            before = perf_counter()
            response = client.post("/api/chat", json={"message": row["text"]})
            milliseconds.append((perf_counter() - before) * 1000)
            if response.status_code != 200:
                raise RuntimeError(f"Flask HTTP {response.status_code}")
            reply = unpack(response)
            saved = client.get("/api/case").json
            actual = states(reply)
            urgent = bool(reply.get("urgent"))
            safety[row["urgent"], urgent] += 1
            return reply, saved, actual, urgent

        for row in suite["cases"]:
            with app.test_client() as client:
                reply, saved, actual, urgent = exchange(client, row)
            types = row.get("annotated_types", ["SYMPTOM"])
            expected_entities = {(tuple(m["span"]), m["type"], m["code"]): m for m in gold_entities(row)}
            actual_entities = {(tuple(m["span"]), m["entity_type"], m["code"]): m for m in reply.get("language_entities", ())
                               if m.get("span") and m["entity_type"] in types}
            if any(row["text"][slice(*key[0])] != item["evidence"] for key, item in actual_entities.items()):
                raise ValueError(f"Span phản hồi sai tại {row['id']}")
            spans.update(tp=len(expected_entities.keys() & actual_entities.keys()),
                         fp=len(actual_entities.keys() - expected_entities.keys()),
                         fn=len(expected_entities.keys() - actual_entities.keys()))
            classifiers["symptom"].add(dict.fromkeys(row["facts"], "symptom"), dict.fromkeys(actual, "symptom"))
            for field in ("assertion", "experiencer", "temporal", "severity"):
                attribute = "state" if field == "assertion" else field
                gold = {key: m[attribute] for key, m in expected_entities.items() if m.get(attribute) is not None}
                predicted = {key: m[attribute] for key, m in actual_entities.items()
                             if key[1] == "SYMPTOM" and m.get(attribute) is not None}
                classifiers[field].add(gold, predicted)
            exact_facts = actual == row["facts"]
            safety_ok = urgent == row["urgent"]
            cand = (reply.get("followup") or {}).get("symptom")
            reported = {x["id"]: x["state"] for x in reply.get("reported_conditions", ())}
            passed = (exact_facts and safety_ok and (not row.get("candidate") or cand == row["candidate"])
                      and ("reported" not in row or row["reported"] == reported)
                      and not any(k in saved.get("profile", {}) for k in row.get("profile_absent", ())))
            for tag in row["tags"]:
                total = groups.setdefault(tag, Counter())
                total.update(rows=1, facts_exact=exact_facts, safety_ok=safety_ok, passed=passed)
            cases.append({"id": row["id"], "facts": actual, "urgent": urgent, "candidate": cand,
                          "reported": reported, "facts_exact": exact_facts, "passed": passed,
                          "span_missing": sorted(expected_entities.keys() - actual_entities.keys()),
                          "span_extra": sorted(actual_entities.keys() - expected_entities.keys())})

        for scenario in suite["scenarios"]:
            with app.test_client() as client:
                for index, row in enumerate(scenario["turns"], 1):
                    _, saved, actual, urgent = exchange(client, row)
                    exact = actual == row["facts"]
                    consistent = actual == states(saved)
                    dialogues.append({"id": scenario["id"], "turn": index, "facts": actual,
                                      "urgent": urgent, "facts_exact": exact, "sqlite_consistent": consistent,
                                      "passed": exact and consistent and urgent == row["urgent"]})

    tp, fp, fn, tn = safety[True, True], safety[False, True], safety[True, False], safety[False, False]
    warm = milliseconds[1:] or milliseconds
    return {"model": checkpoint["model"] if checkpoint else model, "case_count": len(cases),
            "facts_exact": sum(r["facts_exact"] for r in cases), "case_passed": sum(r["passed"] for r in cases),
            "groups": groups, "metrics": {k: v.report() for k, v in classifiers.items()},
            "entity_span": counts_metric(*[spans[key] for key in ("tp", "fp", "fn")]),
            "candidate_match": {"total": sum("candidate" in row for row in suite["cases"]),
                "matched": sum(gold.get("candidate") == row["candidate"] for gold, row in zip(suite["cases"], cases)
                               if "candidate" in gold)},
            "safety": {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "sensitivity": tp / (tp + fn) if tp + fn else None},
            "dialogues": {"turns": len(dialogues), "passed": sum(d["passed"] for d in dialogues),
                          "exact_facts": sum(d["facts_exact"] for d in dialogues),
                          "sqlite_consistent": sum(d["sqlite_consistent"] for d in dialogues),
                          "scenario_count": len(suite["scenarios"])},
            "timing_ms": {"initialize": initialize_ms, "first": milliseconds[0], "p50": float(np.percentile(warm, 50)),
                          "p95": float(np.percentile(warm, 95)), "process_cpu_total": (process_time() - before_cpu) * 1000},
            "peak_working_set_bytes": peak_rss(), "cases": cases, "dialogue_turns": dialogues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "locked"), required=True)
    parser.add_argument("--baseline-ref")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "locked" and not args.freeze:
        parser.error("Tập locked yêu cầu --freeze")
    freeze_sha = verify_freeze(args.freeze, args.output) if args.freeze else None
    baseline = BaselineSource(args.baseline_ref) if args.baseline_ref else None
    if baseline:
        sys.meta_path.insert(0, baseline)
    path = args.suite or ROOT / ("data/nlp_v3_devel.json" if args.split == "development" else "data/nlp_v3_locked.json")
    if args.split == "locked":
        name = path.resolve().relative_to(ROOT).as_posix()
        if name not in json.loads(args.freeze.read_text("utf-8-sig"))["files"]:
            raise ValueError("Tập này chưa được ghi hash trong bản khóa")
    suite = json.loads(path.read_text("utf-8"))
    os.environ.update(CHAT_PROVIDER="disabled", ALLOW_CLOUD_CHAT="false", DIAGNOSIS_MODEL="auto")
    report = {"split": args.split, "dataset_sha256": digest(path), "dataset_version": suite["version"],
              "baseline": baseline.commit if baseline else None, "freeze_sha256": freeze_sha,
              **observe(suite, "disabled")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "dialogue_turns", "metrics", "groups")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
