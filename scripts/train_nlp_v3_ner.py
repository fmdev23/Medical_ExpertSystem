"""Thực nghiệm NER PhoNER_COVID19 cục bộ. Fit/validation và test khóa chạy riêng."""
import argparse
from collections import Counter
from hashlib import sha1
import json
from pathlib import Path
import random
import re
import sys
from time import perf_counter

from scripts.evaluate_nlp_v3 import BaselineSource, counts_metric, digest, verify_freeze


LABEL = "SYMPTOM_AND_DISEASE"
TARGET = {"B-" + LABEL, "I-" + LABEL}
BASELINE = "b6b45451d9a87fa5c60c02c2d0f3d6e0dc952adf"
REVISION = "9af190aa76adcfad0a2d14fab9bcab2b252c9c2e"
BLOBS = {"train": "f8d77de35346dacb2bf6a862b8269115299bd753",
         "dev": "d07e12a283300452e9b8e4e4930f7a5ad0a76ccb",
         "test": "24fea1900dcf84fb386a8592b8a793652f10e1a4"}
SEED = 42


def read_split(folder, split, seen):
    from nlp_text import search_key
    path = folder / f"{split}_syllable.json"
    raw = path.read_bytes()
    blob = sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    if blob != BLOBS[split]:
        raise ValueError(f"Sai blob nguồn PhoNER cho {split}")
    duplicates, multi_label, unknown = Counter(), Counter(), Counter()
    rows = []
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        words, tags = row["words"], row["tags"]
        if not words or len(words) != len(tags) or not all(isinstance(w, str) and w for w in words):
            raise ValueError(f"Schema bất thường tại {split}/{number}")
        if any(re.fullmatch(r"O|[BI]-[A-Z_]+", tag) is None for tag in tags):
            raise ValueError(f"Nhãn BIO bất thường tại {split}/{number}")
        key = tuple(re.findall(r"[a-z]+|#|[^\W\d_]", re.sub(r"\d+", "#", search_key(" ".join(words)))))
        labels = [tag if tag in TARGET else "O" for tag in tags]
        previous = seen.get(key)
        if previous:
            source, old_labels = previous
            duplicates[source] += 1
            multi_label[source] += old_labels != labels
            continue
        seen[key] = (split, labels)
        rows.append((words, labels))
        unknown.update(tag for tag in tags if tag not in TARGET and tag != "O")
    return rows, {"raw_rows": len(rows) + sum(duplicates.values()), "kept_rows": len(rows),
                  "duplicates_by_earlier_split": dict(duplicates), "nonidentical_labels_for_duplicate": dict(multi_label),
                  "mapped_outside_tag_count": sum(unknown.values()), "sha256": digest(path), "blob_sha1": blob}


def gold_spans(words, tags):
    from extension_training import entity_spans
    # PhoNER preserves syllables, so use a single deterministic space for every method.
    offsets = [0]
    for word in words:
        offsets.append(offsets[-1] + len(word) + 1)
    return {(offsets[start], offsets[end] - 1) for start, end, _ in entity_spans(tags)}


def summarize(rows, predictor):
    counts = Counter()
    start = perf_counter()
    for (words, tags), result in zip(rows, predictor(rows), strict=True):
        expected = gold_spans(words, tags)
        counts.update(tp=len(expected & result), fp=len(result - expected), fn=len(expected - result))
    return {"rows": len(rows), "seconds": perf_counter() - start,
            **counts_metric(*[counts[k] for k in ("tp", "fp", "fn")])}


def lookup_from_train(rows):
    return {" ".join(" ".join(words)[a:b].lower().split())
            for words, tags in rows for a, b in gold_spans(words, tags)}


def lookup_spans(rows, vocabulary):
    if not vocabulary:
        raise ValueError("Từ điển huấn luyện rỗng")
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(vocabulary, key=lambda s: (-len(s), s)))) + r")(?!\w)")
    return ({m.span() for m in pattern.finditer(" ".join(words).lower())} for words, _ in rows)


def runtime_spans(rows):
    from medical_entities import find_entities
    from nlp import extract_symptoms_with_context
    for words, _ in rows:
        text = " ".join(words)
        semantics = extract_symptoms_with_context(text, allow_other_subject=True)
        candidates = find_entities(text) + semantics.get("all_mentions", semantics["mentions"])
        # The source label merges both concepts. Keep the longest when projections overlap.
        spans = {tuple(m["span"]) for m in candidates if m["entity_type"] in {"SYMPTOM", "DISEASE"} and m.get("span")}
        chosen = []
        for a, b in sorted(spans, key=lambda p: (p[0]-p[1], p)):
            if not any(a < end and start < b for start, end in chosen):
                chosen.append((a, b))
        yield set(chosen)


def tag_rows(rows, predictions):
    end = 0
    for words, _ in rows:
        start, end = end, end + len(words)
        yield gold_spans(words, predictions[start:end])


class FrozenE5:
    """Mã hóa đóng băng. Đầu BIO tuyến tính được fit ngoài encoder."""

    def __init__(self, folder):
        sys.path.append(str((folder / "deps").resolve()))
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"), options=options,
                                           providers=["CPUExecutionProvider"])
        self.inputs = {x.name for x in self.session.get_inputs()}
        self.versions = {"onnxruntime": ort.__version__, "weights_sha256": digest(folder / "model_quantized.onnx"),
                         "tokenizer_sha256": digest(folder / "tokenizer.json")}

    def encode(self, rows):
        import numpy as np

        batches = []
        for base in range(0, len(rows), 12):
            batch = rows[base:base + 12]
            enc = self.tokenizer.encode_batch([words for words, _ in batch], is_pretokenized=True)
            ids = np.asarray([r.ids for r in enc], dtype=np.int64)
            masks = np.asarray([r.attention_mask for r in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": masks, "token_type_ids": np.zeros_like(ids)}
            last = self.session.run(None, {key: feed[key] for key in self.inputs})[0]
            for (words, _), tokens, hidden in zip(batch, enc, last, strict=True):
                vectors = np.zeros((len(words), hidden.shape[1]), dtype=np.float32)
                previous = None
                for word, vector in zip(tokens.word_ids, hidden, strict=True):
                    if word is not None and word != previous:
                        vectors[word] = vector
                    previous = word
                batches.append(vectors)
        return np.vstack(batches)


def labels(rows):
    return [label for _, tags in rows for label in tags]


def predict_dense(model, dense):
    prediction = model.predict(dense)
    prediction[(dense == 0).all(axis=1)] = "O"
    return prediction


def fit(args):
    import joblib
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    from extension_training import flatten

    args.run.mkdir(parents=True, exist_ok=False)
    seen = {}
    train, train_audit = read_split(args.source, "train", seen)
    valid, valid_audit = read_split(args.source, "dev", seen)
    train_x, train_y, valid_x = flatten(train), labels(train), flatten(valid)
    config, best, highest = [], None, -1
    for c in (0.25, 1.0):
        model = make_pipeline(DictVectorizer(), LinearSVC(C=c, max_iter=4000, random_state=SEED))
        t = perf_counter()
        model.fit(train_x, train_y)
        fit_seconds = perf_counter() - t
        metrics = summarize(valid, lambda rows: tag_rows(rows, model.predict(valid_x)))
        config.append({"C": c, "fit_s": fit_seconds, "validation": metrics})
        print(f"LinearSVC C={c}, validation F1={metrics['f1']:.4f}", flush=True)
        if metrics["f1"] > highest:
            best, highest = model, metrics["f1"]
    bundle = {"statistical": best, "source_revision": REVISION}
    e5_result = None
    if args.e5:
        selected = random.Random(SEED).sample(train, min(len(train), 512))
        encoder = FrozenE5(args.e5)
        t = perf_counter()
        dense_train = encoder.encode(selected)
        encoding_s = perf_counter() - t
        t = perf_counter()
        head = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=SEED)
        head.fit(dense_train, labels(selected))
        fit_s = perf_counter() - t
        t = perf_counter()
        dense_valid = encoder.encode(valid)
        e5_result = {"train_rows": len(selected), "train_encoding_s": encoding_s, "fit_s": fit_s,
                     "validation_encoding_s": perf_counter() - t,
                     "validation": summarize(valid, lambda rows: tag_rows(rows, predict_dense(head, dense_valid))),
                     **encoder.versions}
        print(f"E5 đóng băng + đầu SVM, validation F1={e5_result['validation']['f1']:.4f}", flush=True)
        bundle["frozen_e5_head"] = head
    target = args.run / "phoner-ner-experimental.joblib"
    joblib.dump(bundle, target, compress=3)
    dictionary = lookup_from_train(train)
    report = {"seed": SEED, "revision": REVISION, "scope": "local educational research, restricted corpus",
              "validation_only": True, "splits": {"train": train_audit, "validation": valid_audit},
              "selection": {"metric": "validation strict span F1", "C": best[-1].C},
              "official_dictionary": summarize(valid, runtime_spans),
              "train_dictionary": summarize(valid, lambda rows: lookup_spans(rows, dictionary)),
              "statistical": config, "frozen_e5_head": e5_result, "model_sha256": digest(target)}
    (args.run / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def test(args):
    output = args.run / f"test-{args.variant}.json"
    freeze = verify_freeze(args.freeze, output)
    baseline = args.variant == "v2"
    if baseline:
        sys.meta_path.insert(0, BaselineSource(BASELINE))
    seen = {}
    train, _ = read_split(args.source, "train", seen)
    read_split(args.source, "dev", seen)
    held, audit = read_split(args.source, "test", seen)
    report = {"variant": args.variant, "freeze_sha256": freeze, "test": audit,
              "runtime_rules": summarize(held, runtime_spans)}
    if not baseline:
        import joblib
        from extension_training import flatten

        info = json.loads((args.run / "validation.json").read_text("utf-8"))
        checkpoint = args.run / "phoner-ner-experimental.joblib"
        if digest(checkpoint) != info["model_sha256"]:
            raise ValueError("Checkpoint không khớp phép fit đã khóa")
        model = joblib.load(checkpoint)
        dictionary = lookup_from_train(train)
        report["train_dictionary"] = summarize(held, lambda rows: lookup_spans(rows, dictionary))
        report["statistical"] = summarize(held, lambda rows: tag_rows(rows, model["statistical"].predict(flatten(rows))))
        if "frozen_e5_head" in model:
            encoder = FrozenE5(args.e5)
            start = perf_counter()
            dense = encoder.encode(held)
            report["frozen_e5_head"] = {"encoding_seconds": perf_counter() - start,
                **summarize(held, lambda rows: tag_rows(rows, predict_dense(model["frozen_e5_head"], dense)))}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--e5", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--variant", choices=("v2", "v3"), default="v3")
    args = parser.parse_args()
    if args.stage == "test":
        if not args.freeze:
            parser.error("Test yêu cầu --freeze")
        test(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
