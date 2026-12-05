"""Tính Macro-F1 theo mã triệu chứng từ quan sát đã khóa, không chạy lại ứng dụng."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.evaluate_nlp_v3 import counts_metric, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    sha = digest(args.suite)
    suite = json.loads(args.suite.read_text("utf-8-sig"))
    expected = {row["id"]: set(row["facts"]) for row in suite["cases"]}
    labels = set.union(set(), *expected.values())
    measurements = []
    for path in args.reports:
        previous = json.loads(path.read_text("utf-8-sig"))
        if previous["dataset_sha256"] != sha:
            raise ValueError(f"Hash dataset không khớp {path}")
        observed = {row["id"]: set(row["facts"]) for row in previous["cases"]}
        if len(previous["cases"]) != len(observed) or observed.keys() != expected.keys():
            raise ValueError(f"ID quan sát không khớp {path}")
        labels.update(set.union(set(), *observed.values()))
        measurements.append((path, observed))
    results = {}
    for path, observed in measurements:
        counts = {code: Counter() for code in sorted(labels)}
        for identifier, gold in expected.items():
            actual = observed[identifier]
            for code in gold & actual:
                counts[code]["tp"] += 1
            for code in actual - gold:
                counts[code]["fp"] += 1
            for code in gold - actual:
                counts[code]["fn"] += 1
        keys = ("tp", "fp", "fn")
        by_code = {code: counts_metric(*(row[k] for k in keys)) for code, row in counts.items()}
        results[path.stem] = {"existing_report_sha256": digest(path), "by_code": by_code,
                             "macro_f1": sum(row["f1"] for row in by_code.values()) / len(by_code),
                             "micro": counts_metric(*(sum(row[k] for row in counts.values()) for k in keys))}
    report = {"dataset_sha256": sha, "cases": len(expected), "label_set": sorted(labels), "results": results}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(json.dumps({k: {"macro_f1": v["macro_f1"], "micro": v["micro"]} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
