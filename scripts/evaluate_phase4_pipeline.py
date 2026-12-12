"""Đối chiếu mã DDXPlus và cách nhập tiếng Việt qua API, trên nhóm Phase 4."""
import argparse
import json
from pathlib import Path
import zipfile

import joblib
from threadpoolctl import threadpool_limits

from diagnosis import ARTIFACT
from diagnosis_data import DDX_SPLITS, Case, ddx_archive, ddx_features, ddx_mapping, ddx_rows, fingerprint
from scripts.benchmark_phase2_reasoning import dialogue_tests


def evaluate(manifest, destination, sample_size):
    split = json.loads(manifest.read_text("utf-8"))
    indices = {int(identifier.split(":")[1]): (identifier, group, vector)
               for identifier, group, vector in split["rows"]}
    cases = {}
    with zipfile.ZipFile(ddx_archive()) as archive:
        evidences = json.loads(archive.read("release_evidences.json"))
        mapping = ddx_mapping(evidences)
        with ddx_rows(archive, DDX_SPLITS["test"]) as reader:
            for index, row in enumerate(reader, 1):
                if index not in indices:
                    continue
                identifier, group, vector = indices[index]
                features, projected, partial, tokens = ddx_features(row, evidences, mapping)
                assert fingerprint([int(row["AGE"]), row["SEX"], tokens]) == group
                assert fingerprint(sorted(features)) == vector
                cases[index] = Case(identifier, group, features, row["PATHOLOGY"], partial, projected)
    assert len(cases) == len(indices)
    ordered = [cases[index] for index in indices]
    bundle = joblib.load(ARTIFACT)
    report = dialogue_tests(ordered, sample_size, bundle, set(bundle["symptoms"]))
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print({key: {metric: row[metric] for metric in ("eligible", "parser_exact", "stored_facts_exact", "decision_agreement")}
           for key, row in report["results"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--sample", default=64, type=int)
    args = cli.parse_args()
    if args.sample < 2:
        cli.error("Số ca mẫu cần từ 2 trở lên.")
    with threadpool_limits(limits=1):
        evaluate(args.split, args.output, args.sample)
