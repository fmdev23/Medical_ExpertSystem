"""Offline CPU evaluation of the pinned multilingual E5 ONNX export."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time


REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--symptom-classifier", type=Path)
    parser.add_argument("--phase2-split", choices=("development", "locked"))
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.phase2_split == "locked":
        from scripts.evaluate_nlp_v3 import verify_freeze
        if not args.freeze:
            parser.error("Tập locked cần tham số --freeze")
        freeze_sha = verify_freeze(args.freeze, args.output)
    else:
        freeze_sha = None
    sys.path.append(str(args.model_dir.resolve() / "deps"))
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    from chatbot import symptom_language_candidates
    from nlp import SYMPTOM_DISPLAY, SYMPTOM_KEYWORDS_RAW, extract_symptoms_with_context, fold_text
    from scripts.benchmark_nlp_v2 import ROOT, read_cases, peak_rss
    from symptom_ranking import SEARCH_TERMS, rank_candidates

    start = time.perf_counter()
    tokenizer_file = args.model_dir / "tokenizer.json"
    weight_file = args.model_dir / "model_quantized.onnx"
    tok = Tokenizer.from_file(str(tokenizer_file))
    tok.enable_truncation(max_length=64)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(weight_file), options, providers=["CPUExecutionProvider"])
    wanted = {i.name for i in session.get_inputs()}

    def encode(texts):
        tokens = tok.encode_batch(texts)
        ids = np.array([t.ids for t in tokens], dtype=np.int64)
        mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        fields = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(None, {k: fields[k] for k in wanted})[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

    cold_load_ms = (time.perf_counter() - start) * 1000
    codes = sorted(SYMPTOM_DISPLAY)
    corpus = [f"passage: {SYMPTOM_DISPLAY[code]}. " + ", ".join(
        (*SEARCH_TERMS.get(code, ()), *SYMPTOM_KEYWORDS_RAW[code][:4])) for code in codes]
    start = time.perf_counter()
    normalized = np.vstack([encode(corpus[i:i + 12]) for i in range(0, len(corpus), 12)])
    index_build_ms = (time.perf_counter() - start) * 1000
    evidence = ROOT / "data/diagnosis_vi_cases.json"
    legacy = json.loads(evidence.read_text("utf-8"))
    groups = {split: [(r["text"], {r["candidate"]}) for r in read_cases()["cases"]
                      if r["split"] == split and "candidate" in r] for split in ("development", "challenge")}
    groups["legacy_explicit"] = [(text, {code for code, state in case["expected"].items() if state == "present"})
                                 for case in legacy["groups"] for text in case["utterances"]
                                 if any(state == "present" for state in case["expected"].values())]
    if args.phase2_split:
        suffix = "devel" if args.phase2_split == "development" else "locked"
        source = json.loads((ROOT / f"data/nlp_v3_{suffix}.json").read_text("utf-8"))
        groups = {args.phase2_split: [(row["text"], {row["candidate"]}) for row in source["cases"] if row.get("candidate")]}
    classifier = None
    if args.symptom_classifier:
        from joblib import load
        classifier = load(args.symptom_classifier)
    raw = {}
    for name, samples in groups.items():
        records = []
        for text, expected in samples:
            start = time.perf_counter()
            embedding = encode(["query: " + text])[0]
            order = np.argsort(-(normalized @ embedding))
            e5_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            lexical = [code for code, _ in rank_candidates(text)]
            tfidf_ms = (time.perf_counter() - start) * 1000
            records.append((expected, [codes[i] for i in order], lexical, e5_ms, tfidf_ms))
        raw[name] = {}
        for method, rank_idx, time_idx in (("e5_quantized", 1, 3), ("char_tfidf", 2, 4)):
            count = len(samples)
            raw[name][method] = {"queries": count, "precision_at_1": sum(bool(row[0] & set(row[rank_idx][:1]))
                        for row in records) / count, "recall_at_3": sum(len(row[0] & set(row[rank_idx][:3])) / len(row[0])
                        for row in records) / count, "mrr": sum(next((1 / idx for idx, code in enumerate(
                            row[rank_idx], 1) if code in row[0]), 0.0) for row in records) / count,
                        "p50_ms": float(np.percentile([r[time_idx] for r in records], 50)),
                        "p95_ms": float(np.percentile([r[time_idx] for r in records], 95))}
        if name != "legacy_explicit" and classifier is not None:
            counts = dict.fromkeys(("dictionary_rules", "baseline_lexical_hint",
                                    "rules_then_tfidf", "rules_then_classifier", "rules_then_e5"), 0)
            for (text, expected), (_, dense, sparse, _, _) in zip(samples, records, strict=True):
                exact = extract_symptoms_with_context(text)["confirmed"][:1]
                hinted = list(symptom_language_candidates(text))[:1]
                variants = {"dictionary_rules": exact, "baseline_lexical_hint": exact or hinted,
                            "rules_then_tfidf": exact or sparse[:1],
                            "rules_then_classifier": exact or classifier.predict([fold_text(text)]),
                            "rules_then_e5": exact or dense[:1]}
                for method, proposed in variants.items():
                    counts[method] += bool(expected.intersection(proposed))
            raw[name]["paired_top_1"] = {"queries": len(samples), "correct": counts}

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    data = {"model": "Xenova/multilingual-e5-small", "revision": REVISION, "engine": ort.__version__,
            "system": platform.system(), "cpu_threads": 2, "model_bytes": weight_file.stat().st_size,
            "weight_sha256": digest(weight_file), "tokenizer_sha256": digest(tokenizer_file),
            "cold_load_ms": cold_load_ms, "index_build_ms": index_build_ms, "peak_working_set_bytes": peak_rss(),
            "scope": "Canonical symptom retrieval. The two indexes use different text representations.",
            "results": raw}
    if args.phase2_split:
        data["phase2_split"] = args.phase2_split
        data["freeze_sha256"] = freeze_sha
    if args.symptom_classifier:
        data["classifier_sha256"] = digest(args.symptom_classifier)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
