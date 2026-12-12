"""Đo DDXPlus với dữ kiện thưa và chọn chính sách trên validation."""
import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import platform
import random
from time import perf_counter
import zipfile

import joblib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from chatbot import contextual_assessment, guidance_data, question_for_partial_match
from conversation import merge_facts, new_conversation
from diagnosis import ARTIFACT, rank_scores
from diagnosis_data import DDX_SPLITS, SEED, ddx_archive, ddx_mapping, ddx_rows, fingerprint, load_dataset, sha256_file
from diagnosis_training import fit_variant, inputs, metrics, model_families
from safety import assess_safety
from scripts.benchmark_phase2_reasoning import LABEL_BY_DISEASE, TEST_SEED, model_observation, rule_observation, signs, split_info
from scripts.compare_diagnosis import thresholds, unused_test_rows


STRATEGIES = ("opening", "random", "reverse")
DEPTHS = ("E0", "E1", "E2", "E3", "E4", "E5", "EF", "ED")
FINAL_SEED = SEED + 404


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def openings(cases, split):
    indexes = {int(case.row_id.split(":")[1]) for case in cases}
    with zipfile.ZipFile(ddx_archive()) as archive:
        mapping = ddx_mapping(json.loads(archive.read("release_evidences.json")))
        with ddx_rows(archive, DDX_SPLITS[split]) as reader:
            return {f"{split}:{i}": "symptom:" + mapping.get(row["INITIAL_EVIDENCE"], "")
                    for i, row in enumerate(reader, 1) if i in indexes}


def ordered(case, start, strategy):
    keys = sorted(case.dialogue)
    random.Random(fingerprint([SEED, case.row_id, "phase4"])).shuffle(keys)
    if strategy == "reverse":
        keys.reverse()
    elif strategy == "opening" and start in keys:
        keys.remove(start)
        keys.insert(0, start)
    return keys


def project(case, start, strategy, depth):
    if depth == "ED":
        return case.features
    keys = ordered(case, start, strategy)
    count = len(keys) if depth == "EF" else int(depth[1])
    if len(keys) < count or (depth == "EF" and not keys):
        return None
    return dict.fromkeys(keys[:count], 1)


def peak_rss_mib():
    if os.name != "nt":
        import resource
        divisor = 2**20 if platform.system() == "Darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
    class Memory(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong), *
                    [(name, ctypes.c_size_t) for name in ("peak_working", "working", "peak_paged",
                     "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]]
    info = Memory()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(info), info.cb):
        raise ctypes.WinError()
    return info.peak_working / 2**20


def ranking(model, cases, values):
    y = np.asarray([case.label for case in cases])
    started = perf_counter()
    order, _ = rank_scores(model, values)
    elapsed = perf_counter() - started
    result = metrics(y, order[:, 0], model.classes_)
    result["weighted_f1"] = f1_score(y, order[:, 0], average="weighted", zero_division=0)
    result["top_3_accuracy"] = float(np.any(order[:, :3] == y[:, None], axis=1).mean())
    result["batch_ms_per_row"] = elapsed * 1000 / len(cases)
    return result


def views(cases, starts, strategy, depth):
    return [(case, value) for case in cases
            if (value := project(case, starts.get(case.row_id), strategy, depth)) is not None]


def sparse_score(model, cases, starts):
    scores = []
    for strategy in STRATEGIES:
        for depth in DEPTHS[1:6]:
            rows, values = zip(*views(cases, starts, strategy, depth))
            ranks, _ = rank_scores(model, values)
            scores.append(f1_score([case.label for case in rows], ranks[:, 0], labels=model.classes_,
                                   average="macro", zero_division=0))
    return float(np.mean(scores))


def fit_candidates(training, tuning, starts, baseline):
    families = model_families()
    x, y = inputs(training, augment=True)
    models = {"deployed_nb": baseline}
    trials = {"deployed_nb": [{"validation_sparse_macro_f1": sparse_score(baseline, tuning, starts)}]}
    for name in ("logistic_regression", "linear_svm"):
        estimator, choices = families[name]
        best = -1
        trials[name] = []
        for parameters in choices:
            model, seconds, notices = fit_variant(estimator, parameters, x, y)
            score = sparse_score(model, tuning, starts)
            trials[name].append({"parameters": parameters, "validation_sparse_macro_f1": score,
                                 "fit_seconds": seconds, "warnings": notices})
            if score > best:
                models[name], best = model, score
        print(name, "macro-F1 validation thưa", round(best, 4), flush=True)
    return models, trials


def calibration_views(cases, starts):
    pairs = []
    for case in cases:
        available = min(5, len(case.dialogue))
        if available >= 2:
            draw = int(fingerprint([SEED, case.row_id, "calibration"])[:8], 16)
            value = project(case, starts.get(case.row_id), STRATEGIES[draw % 3], f"E{2 + draw % (available - 1)}")
            pairs.append((case, value))
    return zip(*pairs)


def corroborations(model, cases, values, rules, scope):
    candidates = model_observation(model, cases, values, rules, scope)
    # An ML result is never accepted by this protocol independently of the Knowledge Base.
    return [candidate if candidate and candidate[0] == rule[1] else None
            for candidate, rule in zip(candidates, rules)]


def decisions(cases, observations, margins):
    predicted = [item[0] if item and item[0] in margins and item[1] >= margins[item[0]] else None
                 for item in observations]
    shown = sum(label is not None for label in predicted)
    correct = sum(label == case.label for case, label in zip(cases, predicted))
    return {"rows": len(cases), "shown": shown, "correct": correct, "coverage": shown / len(cases),
            "rejected": len(cases) - shown, "selective_risk": (shown - correct) / shown if shown else None,
            "accuracy_when_shown": correct / shown if shown else None,
            "accepted_by_label": dict(Counter(label for label in predicted if label))}


def prospective_question(conv, asked):
    """Ưu tiên câu có thể hoàn tất một quy tắc hiện còn thiếu đúng một dữ kiện."""
    available = set(conv["facts"]) | asked
    outcomes = []
    for code in sorted({code for rule in guidance_data()["assessment_rules"] if not rule.get("priority")
                        for code in (*rule["required"], *rule.get("any", ()))} - available):
        probe = {**conv, "confirmed_symptoms": [*conv["confirmed_symptoms"], code]}
        result = contextual_assessment(probe)
        if result and result["results"] and not result["priority"]:
            first = result["results"][0]
            if first["disease"] in LABEL_BY_DISEASE and code in first["supporting"]:
                outcomes.append((-len(first["supporting"]), code))
    return {"symptom": min(outcomes)[1]} if outcomes else question_for_partial_match(conv, asked)


def simulate_interview(cases, starts, scope):
    eligible = [case for case in cases if case.dialogue]
    report = {}
    for name, strategy in (("current", question_for_partial_match), ("prospective", prospective_question)):
        totals = Counter()
        for case in eligible:
            available = signs(case.dialogue)
            conv = new_conversation()
            conv["profile"]["age_group"] = "adult"
            initial = ordered(case, starts.get(case.row_id), "opening")[0].removeprefix("symptom:")
            merge_facts(conv, {"confirmed": [initial]})
            asked = set()
            for step in range(4):
                if assess_safety("", conv)["urgent"]:
                    totals["safety_stops"] += 1
                    break
                result = contextual_assessment(conv)
                if result and result["priority"]:
                    totals["referral_stops"] += 1
                    break
                label = LABEL_BY_DISEASE.get(result["results"][0]["disease"]) if result and result["results"] else None
                if label in scope:
                    totals.update(reached=1, correct=int(label == case.label), questions_to_reach=step)
                    break
                if step == 3 or not (question := strategy(conv, asked)):
                    break
                code = question["symptom"]
                totals["questions"] += 1
                totals["duplicates"] += code in asked or code in conv["facts"]
                totals["after_unknown"] += any(f["state"] == "unknown" for f in conv["facts"].values())
                asked.add(code)
                field = "confirmed" if code in available else "unknown"
                totals["new_positive"] += field == "confirmed"
                merge_facts(conv, {field: [code]})
        report[name] = {**totals, "eligible": len(eligible),
                        "mean_questions_to_reach": totals["questions_to_reach"] / totals["reached"] if totals["reached"] else None}
    return report


def run(out, per_label, pilot_split=None):
    wall = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    source = load_dataset("ddxplus")
    bundle = joblib.load(ARTIFACT)
    known, scope = set(bundle["symptoms"]), set(bundle["policy"])
    training = source.splits["train"]
    validation = source.splits["validation"]
    # Keep identical full feature vectors together across the two validation roles.
    key = lambda case: fingerprint(sorted(case.features))
    train_vectors = {key(case) for case in training}
    fresh_validation = [case for case in validation if key(case) not in train_vectors]
    tuning = [case for case in fresh_validation if int(key(case)[-1], 16) % 2]
    calibration = [case for case in fresh_validation if not int(key(case)[-1], 16) % 2]
    starts = openings(fresh_validation, "validation")
    models, trials = fit_candidates(training, tuning, starts, bundle["pipeline"])
    winner = max(trials, key=lambda name: max(t["validation_sparse_macro_f1"] for t in trials[name]))
    val_cases, val_values = calibration_views(calibration, starts)
    val_rules = [rule_observation(signs(value), known) for value in val_values]
    policies, grids, validation_results = {}, {}, {}
    for name, model in models.items():
        obs = corroborations(model, val_cases, val_values, val_rules, scope)
        valid = [item for item in obs if item]
        policies[name] = thresholds(valid)
        gaps = [item[1] for item in valid]
        grids[name] = sorted({0.0, *np.quantile(gaps, [.25, .5, .75, .9, .99]).tolist()}) if gaps else [0.0]
        validation_results[name] = decisions(val_cases, obs, policies[name])
    frozen = {"ranking_winner": winner, "tuning": split_info(tuning), "calibration": split_info(calibration),
              "train": split_info(training), "validation_excluded_matching_train": len(validation) - len(fresh_validation),
              "scope": sorted(scope), "margins": policies, "global_grids": grids,
              "validation_corroboration": validation_results, "trials": trials,
              "validation_ids": {"tuning": [c.row_id for c in tuning], "calibration": [c.row_id for c in calibration]}}
    write(out / "selection.json", frozen)
    # Historical test sets are exclusions only, read after the new thresholds are frozen.
    prior = unused_test_rows(source)
    prior.extend(unused_test_rows(source, seed=TEST_SEED, excluded=prior, per_label=40))
    all_prior = [*prior, *[case for split in source.splits.values() for case in split]]
    seen_vectors = {key(case) for case in all_prior}
    seen_ids = {c.row_id for c in all_prior}
    seen_groups = {c.group for c in all_prior}
    # Include locally saved test manifests even if their sampling differs from
    # the retained Phase 2 script.
    manifests = sorted(Path("artifacts/phase2-diagnostic-reasoning").rglob("split.json"))
    if pilot_split:
        manifests.append(pilot_split)
    for manifest in manifests:
        saved = json.loads(manifest.read_text("utf-8-sig"))
        for identifier, group, value in saved.get("rows", saved.get("test_rows", [])):
            seen_ids.add(identifier)
            seen_groups.add(group)
            if "rows" in saved:
                seen_vectors.add(value)
    sampled = unused_test_rows(source, seed=FINAL_SEED, excluded=prior, per_label=per_label)
    final = []
    for case in sampled:
        if case.row_id not in seen_ids and case.group not in seen_groups and key(case) not in seen_vectors:
            final.append(case)
            seen_vectors.add(key(case))
    assert not {c.row_id for c in final} & seen_ids
    assert not {c.group for c in final} & seen_groups
    start = openings(final, "test")
    common = [c for c in final if len(c.dialogue) >= 5]
    historical_policy = {label: item["margin"] for label, item in bundle["policy"].items()}
    write(out / "split.json", {"final": split_info(final), "count_before_vector_filter": len(sampled),
                               "previous": split_info(all_prior), "excluded_manifests": list(map(str, manifests)),
                               "common": split_info(common),
                               "official_opening_in_projection": sum(start[c.row_id] in c.dialogue for c in final),
                               "rows": [[c.row_id, c.group, key(c)] for c in final]})
    output = {}
    for cohort, population in (("eligible_per_depth", final), ("common_e0_e5", common)):
        output[cohort] = {}
        for strategy in STRATEGIES:
            output[cohort][strategy] = {}
            for depth in DEPTHS:
                pairs = views(population, start, strategy, depth)
                block = {"rows": len(pairs), "excluded": len(population) - len(pairs), "ranking": {}, "selective": {}}
                output[cohort][strategy][depth] = block
                if pairs:
                    cases, values = zip(*pairs)
                    rules = [rule_observation(signs(value), known) for value in values] if depth != "ED" else []
                    if rules:
                        kb = [(rule[1], 0.0, rule[1] == case.label) if rule[1] in scope and not rule[2] and not rule[3]
                              else None for case, rule in zip(cases, rules)]
                        block["selective"]["kb_only_in_scope"] = decisions(cases, kb, dict.fromkeys(scope, 0.0))
                        block["outside_scope_rows"] = sum(case.label not in scope for case in cases)
                    for name, model in models.items():
                        block["ranking"][name] = ranking(model, cases, values)
                        if not rules:
                            continue
                        obs = corroborations(model, cases, values, rules, scope)
                        block["selective"][name] = {
                            "validation_policy": decisions(cases, obs, policies[name]),
                            "curve": [{"margin": cut, **decisions(cases, obs, dict.fromkeys(scope, cut))}
                                      for cut in grids[name]],
                        }
                        if name == "deployed_nb":
                            block["selective"][name]["historical_policy"] = decisions(cases, obs, historical_policy)
    write(out / "metrics.json", {"seed": FINAL_SEED, "source_sha256": sha256_file(ddx_archive()),
                                 "checkpoint_sha256": sha256_file(ARTIFACT), "cohorts": output,
                                 "interview": simulate_interview(final, start, scope),
                                 "peak_rss_mib": peak_rss_mib(), "elapsed_s": perf_counter() - wall,
                                 "platform": platform.platform()})
    print("Đã đánh giá", len(final), "ca; cohort chung", len(common), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--per-label", type=int, default=60)
    cli.add_argument("--pilot-split", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.output, args.per_label, args.pilot_split)
