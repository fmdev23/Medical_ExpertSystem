"""Đối chiếu policy tri thức trên đúng cohort Phase 4, không fit hoặc chọn ngưỡng."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
from zipfile import ZipFile

from diagnosis_data import Case, DDX_SPLITS, ROOT, ddx_archive, ddx_features, ddx_mapping, ddx_rows, fingerprint
from scripts.benchmark_phase2_reasoning import rule_observation, signs
from scripts.benchmark_phase4 import project


def read_projections(split):
    manifest = json.loads(split.read_text("utf-8"))
    references = {int(row_id.split(":")[1]): (row_id, group, vector) for row_id, group, vector in manifest["rows"]}
    evidence_pairs = {"E2": [], "EF": []}
    with ZipFile(ddx_archive()) as archive:
        definitions = json.loads(archive.read("release_evidences.json"))
        mapping = ddx_mapping(definitions)
        with ddx_rows(archive, DDX_SPLITS["test"]) as records:
            for index, row in enumerate(records, 1):
                if index not in references:
                    continue
                row_id, group, vector = references.pop(index)
                full, projected, partial, tokens = ddx_features(row, definitions, mapping)
                if (fingerprint([int(row["AGE"]), row["SEX"], tokens]) != group
                        or fingerprint(sorted(full)) != vector):
                    raise ValueError(f"Source row differs from the Phase 4 manifest: {row_id}")
                case = Case(row_id, group, full, row["PATHOLOGY"], partial, projected)
                opening = "symptom:" + mapping.get(row["INITIAL_EVIDENCE"], "")
                for depth, pairs in evidence_pairs.items():
                    features = project(case, opening, "opening", depth)
                    if features is not None:
                        pairs.append((case, signs(features)))
    if references:
        raise ValueError("Some source rows could not be recovered")
    return evidence_pairs


def scores(pairs, observations, scope):
    displayed = [(case, row[1]) for (case, _), row in zip(pairs, observations)
                 if row[1] in scope and not row[2] and not row[3]]
    correct = sum(case.label == label for case, label in displayed)
    return {"rows": len(pairs), "shown": len(displayed), "correct": correct,
            "rejected": len(pairs) - len(displayed), "coverage": len(displayed) / len(pairs),
            "selective_risk": 1 - correct / len(displayed) if displayed else None,
            "outside_scope_shown": sum(case.label not in scope for case, _ in displayed),
            "shown_by_label": dict(Counter(label for _, label in displayed))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    projections = read_projections(args.split)
    old = json.loads(subprocess.check_output(
        ["git", "show", "16581f5:knowledge_base/patient_guidance.json"], cwd=ROOT))
    scope = {"Bronchitis", "GERD", "Influenza"}
    evidence = {}
    for depth, pairs in projections.items():
        with patch("chatbot.guidance_data", return_value=old):
            before = [rule_observation(set(codes), set()) for _, codes in pairs]
        after = [rule_observation(set(codes), set()) for _, codes in pairs]
        changes = [{"id": case.row_id, "observed": sorted(codes), "source_label": case.label,
                    "before": prior[:4], "after": current[:4]}
                   for (case, codes), prior, current in zip(pairs, before, after) if prior != current]
        evidence[depth] = {"before": scores(pairs, before, scope), "after": scores(pairs, after, scope),
                           "changed": changes, "chills_and_cough_only": [
                               {"id": case.row_id, "source_label": case.label, "before": prior[0], "after": current[0]}
                               for (case, codes), prior, current in zip(pairs, before, after)
                               if set(codes) == {"chills", "cough"}]}
    result = {"scope": "Phase 4 source replay, existing official test cohort; compare Knowledge Base rules only",
              "selection": None, "runtime_corroboration": "research_only", "depths": evidence}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    for depth, row in evidence.items():
        print(depth, row["before"], row["after"], "changes", len(row["changed"]))


if __name__ == "__main__":
    main()
