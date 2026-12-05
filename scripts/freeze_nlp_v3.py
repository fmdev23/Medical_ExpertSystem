"""Ghi hash phiên bản Phase 2 rồi kiểm bộ dữ liệu giữ riêng."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess

from scripts.evaluate_nlp_v3 import BASE_MODULES, ROOT, digest, gold_entities, verify_freeze


def freeze(run, fit_run, extra):
    lock = json.loads((run / "holdout-lock.json").read_text("utf-8-sig"))
    held = lock.get("engineering_path", "data/nlp_v3_locked.json")
    if lock["engineering_sha256"] != digest(ROOT / held):
        raise ValueError("Tập locked đã thay đổi sau khi chốt")
    fit = json.loads((fit_run / "phoner/validation.json").read_text("utf-8"))
    if not fit["validation_only"] or fit["revision"] != lock["external_revision"]:
        raise ValueError("Không có biên bản fit đúng nguồn")
    paths = {name + ".py" for name in BASE_MODULES}
    paths |= {held, "templates/index.html", "static/app.js", "static/style.css", "static/yai-refresh.css",
              "data/nlp_v3_devel.json", "data/nlp_v3_locked.json", "data/nlp_v3_manifest.json",
              "scripts/check_chrome.mjs", "scripts/check_nlp_v3_provider.mjs", "scripts/nlp_v3_provider_fixture.py",
              "scripts/train_nlp_v3_ner.py", "scripts/evaluate_nlp_v3.py", "scripts/freeze_nlp_v3.py",
              "scripts/evaluate_nlp_v2_embedding.py", "scripts/chrome_source_cases.py", "scripts/evaluate_dialogue.py",
              "artifacts/ddxplus_best.joblib", "artifacts/assertion_ml.joblib"}
    paths |= {str(path.resolve().relative_to(ROOT)).replace("\\", "/") for path in (
        run / "holdout-lock.json", fit_run / "phoner/validation.json", fit_run / "phoner/phoner-ner-experimental.joblib", *extra)}
    hashes = {name: digest(ROOT / name) for name in sorted(paths)}
    report = {"frozen_utc": datetime.now(timezone.utc).isoformat(),
              "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
              "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "files": hashes}
    with (run / "freeze.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Đã khóa {len(hashes)} file.")


def audit(run):
    freeze_sha = verify_freeze(run / "freeze.json", run / "engineering-data-audit.json")
    from nlp_text import search_key

    def load(path):
        suite = json.loads(path.read_text("utf-8"))
        cases = {row["id"]: row for row in suite["cases"]}
        if len(cases) != len(suite["cases"]):
            raise ValueError("Trùng ID ca")
        for row in cases.values():
            list(gold_entities(row))
        scenarios = {row["id"]: row for row in suite["scenarios"]}
        turns = sum(len(row["turns"]) for row in scenarios.values())
        originals = [(cid, row["text"]) for cid, row in cases.items()]
        originals += [(cid, " | ".join(turn["text"] for turn in row["turns"])) for cid, row in scenarios.items()]
        normalized = {cid: " ".join(re.findall(r"\w+", search_key(text))) for cid, text in originals}
        return ({row["group"] for row in cases.values()} | scenarios.keys(), normalized,
                {"version": suite["version"], "cases": len(cases), "dialogues": len(scenarios),
                 "turns": turns, "sha256": digest(path), "within_split_duplicate_units": sum(
                     n - 1 for n in Counter(normalized.values()).values())})

    dev_groups, dev, dev_info = load(ROOT / "data/nlp_v3_devel.json")
    lock = json.loads((run / "holdout-lock.json").read_text("utf-8-sig"))
    held_groups, held, held_info = load(ROOT / lock.get("engineering_path", "data/nlp_v3_locked.json"))
    near = []
    for dev_id, a in dev.items():
        for test_id, b in held.items():
            ratio = SequenceMatcher(None, a, b, autojunk=False).ratio()
            if ratio >= .90 and min(len(a), len(b)) >= 16:
                near.append({"development": dev_id, "locked": test_id, "ratio": round(ratio, 4)})
    exact = sorted((a, b) for a, x in dev.items() for b, y in held.items() if x == y)
    report = {"freeze_sha256": freeze_sha, "development": dev_info, "locked": held_info,
              "overlapping_groups": sorted(dev_groups & held_groups), "exact_cross_split_units": exact,
              "near_cross_split_units": near, "near_threshold": .90,
              "limits": "Kiểm trên câu và cả chuỗi hội thoại. Các cụm ngắn dùng chung trong ngôn ngữ tự nhiên có thể lặp."}
    with (run / "engineering-data-audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "audit"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fit-run", type=Path)
    parser.add_argument("--extra", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.run, args.fit_run or args.run, args.extra)
    else:
        audit(args.run)
