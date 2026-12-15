"""Paired model comparison on identical fresh challenge turns, with frozen E5 weights."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter, sleep

import numpy as np

from intent_router import separate_information
from nlp import SYMPTOM_DISPLAY, SYMPTOM_KEYWORDS_RAW, factual_text, split_subject_views
from scripts.benchmark_nlp_v2 import peak_rss
from scripts.evaluate_phase5_3_1 import timing
from scripts.evaluate_phase5_3_2 import cases, fact_scores
from scripts.live_qa import credentials, write_record
from scripts.train_nlp_v3_ner import FrozenE5
from semantic_cloud import Candidate, GROQ_MODELS, complete, contextual_body, decode_contextual_turn
from symptom_ranking import SEARCH_TERMS


def embed(encoder, texts):
    vectors = []
    for base in range(0, len(texts), 12):
        batch = encoder.tokenizer.encode_batch(texts[base:base + 12])
        ids = np.asarray([row.ids for row in batch], dtype=np.int64)
        mask = np.asarray([row.attention_mask for row in batch], dtype=np.int64)
        fields = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = encoder.session.run(None, {key: fields[key] for key in encoder.inputs})[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        vectors.extend(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
    return np.asarray(vectors)


def encoder_trial(folder, examples):
    start = perf_counter()
    encoder = FrozenE5(folder)
    initialized_ms = (perf_counter() - start) * 1000
    codes = sorted(SYMPTOM_DISPLAY)
    catalogue = ["passage: " + SYMPTOM_DISPLAY[code] + ". " + ", ".join(
        (*SEARCH_TERMS.get(code, ()), *SYMPTOM_KEYWORDS_RAW.get(code, ())[:4])) for code in codes]
    index = embed(encoder, catalogue)
    rows = {}
    for sample in examples:
        source = separate_information(split_subject_views(sample["text"])[0].text)[0]
        parts = [text for text in re.split(r"[;,.!?]|\b(?:và|còn|nhưng)\b", factual_text(source)) if len(text.split()) >= 2]
        start = perf_counter()
        hits = {}
        if parts:
            scores = embed(encoder, ["query: " + text.strip() for text in parts]) @ index.T
            for vector in scores:
                choice = int(vector.argmax())
                code = codes[choice]
                hits[code] = max(float(vector[choice]), hits.get(code, 0.0))
        rows[sample["id"]] = {"hits": hits, "ms": round((perf_counter() - start) * 1000, 2)}
    return rows, {**encoder.versions, "initialization_ms": round(initialized_ms, 2), "rss_bytes": peak_rss()}


def metrics(rows, method):
    data = [{"expected": row["expected"], "observed": row[method]} for row in rows]
    return fact_scores(data, "observed")


def score_codes(rows, method):
    summary = metrics(rows, method)
    return {name: summary[name] for name in ("code_tp", "code_fp", "code_fn", "code_precision", "code_recall", "code_f1")}


def as_codes(hits, threshold):
    return {code: "candidate" for code, score in hits.items() if score >= threshold}


def raw_facts(response):
    proposal = response.get("proposal") or {}
    states = {"historical": "unknown", "recurrent": "present"}
    return {f["code"]: states.get(f["state"], f["state"]) for f in proposal.get("facts", []) if f["subject"] == "self"}


def run_comparison(folder, baseline, offline, live, out, *, rival=False):
    def load(path):
        data = json.loads(path.read_text("utf-8"))
        return {row["id"]: row for row in data["rows"] if row["index"] == 1}

    base, new, hybrid = map(load, (baseline, offline, live))
    examples = [{"id": case["id"], "split": case["split"], **case["turns"][0]} for case in cases()
                if len(case["turns"]) == 1 and not case.get("seed") and not case["turns"][0].get("urgent")]
    development = [item for item in examples if item["split"] == "development"]
    embedding, resources = encoder_trial(folder, examples)
    thresholds = {}
    for threshold in (0.72, 0.76, 0.80, 0.84, 0.88, 0.92):
        dev_rows = [{"expected": item["facts"], "e5": as_codes(embedding[item["id"]]["hits"], threshold)} for item in development]
        thresholds[threshold] = score_codes(dev_rows, "e5")
    threshold = max(thresholds, key=lambda x: (thresholds[x]["code_f1"] or 0, x))
    result_rows = []
    remote_calls = []
    if rival and not credentials(False, ("GROQ_API_KEY",))["GROQ_API_KEY"]:
        raise ValueError("Thiếu GROQ_API_KEY")
    for item in examples:
        name = item["id"]
        if item["split"] != "challenge":
            continue
        predicted = as_codes(embedding[name]["hits"], threshold)
        row = {"id": name, "expected": item["facts"], "baseline": base[name]["observed"], "offline": new[name]["observed"],
               "e5": predicted, "e5_ms": embedding[name]["ms"]}
        if name in hybrid:
            call = next(iter(hybrid[name]["calls"]), {})
            raw = raw_facts(call)
            row.update(groq=raw, groq_status=call.get("status"), hybrid=hybrid[name]["observed"],
                       groq_ms=call.get("latency_ms"), hybrid_ms=hybrid[name]["ms"])
            # Shared candidates are evaluated as hints only. Committed facts stay subject to the existing evidence gate.
            row["hybrid_with_e5_hints"] = {**{code: "candidate" for code in predicted.keys() & raw.keys()}, **row["hybrid"]}
            if rival:
                model = "openai/gpt-oss-120b"
                if remote_calls:
                    sleep(14)
                candidate = Candidate("groq", model, *GROQ_MODELS[model][:2], structured=True, reasoning=GROQ_MODELS[model][2])
                data = complete(candidate, item["text"], contextual_body(candidate, item["text"], known={}, pending=None),
                                timeout=4, decoder=decode_contextual_turn)
                remote_calls.append(data)
                row["rival"] = raw_facts(data)
        result_rows.append(row)
    paired = [row for row in result_rows if "groq" in row]
    if not paired:
        raise ValueError("Không có lượt chung giữa Groq và ba phương án còn lại")
    comparison = {method: score_codes(paired, method) for method in ("baseline", "offline", "groq", "e5", "hybrid", "hybrid_with_e5_hints")}
    if rival:
        comparison["rival"] = score_codes(paired, "rival")
    result = {"development_count": len(development), "threshold_selection": thresholds, "threshold": threshold,
              "challenge_count": len(result_rows), "paired_count": len(paired), "paired": comparison,
              "paired_state_groq": metrics(paired, "groq"), "paired_state_hybrid": metrics(paired, "hybrid"),
              "challenge": {key: score_codes(result_rows, key) for key in ("baseline", "offline", "e5")},
              "e5_latency": timing([row["e5_ms"] for row in result_rows]), "e5_resources": resources,
              "rival_calls": remote_calls, "rows": result_rows}
    write_record(out, result)
    print(json.dumps({k: result[k] for k in ("threshold", "challenge_count", "paired_count", "paired", "e5_latency")}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/nlp_v2/experiments/e5"))
    for field in ("baseline", "offline", "live", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--rival", action="store_true")
    args = parser.parse_args()
    run_comparison(args.model_dir, args.baseline, args.offline, args.live, args.output, rival=args.rival)


if __name__ == "__main__":
    main()
