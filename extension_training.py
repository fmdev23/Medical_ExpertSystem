"""Local studies for entity extraction and educational-source retrieval."""
import csv
import io
import json
import platform
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from diagnosis_data import RAW, ROOT, SEED, sha256_file
from diagnosis_training import ARTIFACTS, atomic_output, fit_variant
from knowledge_base import MEDQUAD_TOPICS
from nlp import fold_text


EXTENSIONS = ARTIFACTS / "extensions"
NER_TASK = "vietmed_ner_spans_v1"
LIVEQA_FILE = "TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml"
LIVEQA_SOURCE = "https://github.com/abachaa/LiveQA_MedicalTask_TREC2017/tree/master/TestDataset"
NER_SOURCE = "https://huggingface.co/datasets/leduckhai/VietMed-NER"
MEDQUAD_SOURCE = "https://github.com/abachaa/MedQuAD"
VIBIOMIR_SOURCE = "https://huggingface.co/datasets/AIGuruTinix/ViBioMIR"


def input_file(group, name):
    for path in (RAW / "extension" / group / name, RAW / group / name, RAW / name):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {name} under data/raw")


def parquet_rows(path, columns):
    """Project named fields so that VietMed audio pages stay off the read path."""
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError:
        reader = ROOT / "scripts/read_parquet.mjs"
        dependency = ARTIFACTS / "deps/hyparquet/src/node.js"
        if not dependency.is_file():
            raise RuntimeError("Install pyarrow or restore the local Hyparquet reader.")
        command = ["node", str(reader), sys.executable, str(path), *columns]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            try:
                for line in process.stdout:
                    yield json.loads(line)
                if process.wait() != 0:
                    raise RuntimeError(f"Parquet reader failed for {path.name}")
            finally:
                if process.poll() is None:
                    process.terminate()
        return
    for batch in ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
        yield from batch.to_pylist()


def source_hashes(paths):
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}


def save_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")


def token_features(words):
    folded = [fold_text(word) for word in words]
    features = []
    for index, word in enumerate(folded):
        row = {"word": word, "accented_word": words[index].casefold(), "is_number": str(word.isdigit())}
        for size in (2, 3, 4):
            if len(word) >= size:
                row[f"prefix{size}"] = word[:size]
                row[f"suffix{size}"] = word[-size:]
        for offset in (-2, -1, 1, 2):
            neighbor = index + offset
            row[f"offset{offset}"] = folded[neighbor] if 0 <= neighbor < len(folded) else "<boundary>"
        features.append(row)
    return features


def entity_spans(labels):
    result = []
    start, kind = None, None
    for index, label in enumerate([*labels, "O"]):
        prefix, _, entity = label.partition("-")
        if prefix == "I" and entity == kind:
            continue
        if start is not None:
            result.append((start, index, kind))
        if prefix in {"B", "I"} and entity:
            start, kind = index, entity
        else:
            start, kind = None, None
    return result


def span_metrics(rows, predicted):
    counters = defaultdict(Counter)
    offset = 0
    for words, labels in rows:
        guessed = predicted[offset:offset + len(words)]
        offset += len(words)
        truth = set(entity_spans(labels))
        found = set(entity_spans(guessed))
        for _, _, entity in truth & found:
            counters[entity]["tp"] += 1
        for _, _, entity in found - truth:
            counters[entity]["fp"] += 1
        for _, _, entity in truth - found:
            counters[entity]["fn"] += 1
    if offset != len(predicted):
        raise ValueError("Entity prediction length does not match the split")
    total = sum(counters.values(), Counter())

    def stats(counts):
        tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
        return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                "f1": 2 * tp / max(1, 2 * tp + fp + fn), "support": tp + fn}

    return {"micro": stats(total), "by_entity": {k: stats(v) for k, v in sorted(counters.items())},
            "sentences": len(rows), "tokens": offset}


def flatten(rows):
    return [feature for words, _ in rows for feature in token_features(words)]


def read_ner_splits(paths):
    splits, audit = {}, {}
    seen = set()
    for split, path in paths.items():
        rows = []
        total = dropped = 0
        for row in parquet_rows(path, ["words", "labels"]):
            total += 1
            words, labels = row["words"], row["labels"]
            if not words or len(words) != len(labels) or any(not isinstance(word, str) for word in words):
                raise ValueError(f"Invalid words/labels at {split} row {total}")
            labels = ["O" if tag == "0" else tag for tag in labels]
            if any(not isinstance(tag, str) or not re.fullmatch(r"O|[BI]-.+", tag) for tag in labels):
                raise ValueError(f"Invalid BIO label at {split} row {total}")
            key = " ".join(" ".join(words).casefold().split())
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            rows.append((words, labels))
        if not rows:
            raise ValueError(f"Empty VietMed-NER {split} after filtering")
        splits[split] = rows
        audit[split] = {"raw_sentences": total, "kept_sentences": len(rows), "duplicate_texts_removed": dropped,
                        "tokens": sum(len(words) for words, _ in rows)}
    return splits, audit


def train_vietmed(output, paths):
    splits, audit = read_ner_splits(paths)
    train, validation, test = (splits[s] for s in ("train", "validation", "test"))
    x = flatten(train)
    y = np.asarray([tag for _, labels in train for tag in labels])
    validation_x = flatten(validation)
    best, trials = None, []
    for c in (0.25, 1.0):
        pipeline, seconds, warnings = fit_variant(
            LinearSVC(dual="auto", max_iter=4000, random_state=SEED), {"C": c}, x, y
        )
        result = span_metrics(validation, pipeline.predict(validation_x))
        trial = {"C": c, "validation_span_f1": result["micro"]["f1"], "fit_seconds": seconds, "warnings": warnings}
        trials.append(trial)
        print(f"[ner] LinearSVC C={c} validation span F1={trial['validation_span_f1']:.4f}", flush=True)
        if best is None or trial["validation_span_f1"] > best[1]["validation_span_f1"]:
            best = pipeline, trial
    model, choice = best
    test_results = span_metrics(test, model.predict(flatten(test)))
    by_word = defaultdict(Counter)
    for words, tags in train:
        for word, tag in zip(words, tags):
            by_word[fold_text(word)][tag] += 1
    word_tags = {word: counts.most_common(1)[0][0] for word, counts in by_word.items()}
    baseline = [word_tags.get(fold_text(word), "O") for words, _ in test for word in words]
    path = output / "vietmed_ner.joblib"
    with atomic_output(path) as temporary:
        joblib.dump({"task": NER_TASK, "model": model, "source": NER_SOURCE, "C": choice["C"]}, temporary, compress=3)
    print(f"[ner] held-out span F1={test_results['micro']['f1']:.4f} -> {path.name}", flush=True)
    return {"source": NER_SOURCE, "use": "local_research_text_only", "license_on_card": "unspecified",
            "input_sha256": source_hashes(paths.values()), "columns": ["words", "labels"], "splits": audit,
            "selection": "validation entity span micro F1", "selected_C": choice["C"], "trials": trials,
            "test": test_results, "train_word_lookup_baseline": span_metrics(test, baseline), "artifact": path.name}


def inspect_entities(text, output=EXTENSIONS):
    bundle = joblib.load(output / "vietmed_ner.joblib")
    if bundle["task"] != NER_TASK:
        raise ValueError("Incompatible entity model")
    words = re.findall(r"\w+|[^\w\s]", text)
    if not words:
        return {"task": NER_TASK, "entities": []}
    labels = bundle["model"].predict(token_features(words))
    return {"task": NER_TASK, "source": bundle["source"], "entities": [
        {"text": " ".join(words[start:end]), "entity": entity, "token_start": start, "token_end": end}
        for start, end, entity in entity_spans(labels)
    ]}


def liveqa_questions(path):
    questions = {}
    for item in ET.parse(path).getroot().findall("NLM-QUESTION"):
        qid = item.attrib["qid"].removeprefix("TQ")
        text = item.findtext("NIST-PARAPHRASE") or item.findtext("NLM-Summary")
        if text and text.strip():
            questions[qid] = text.strip()
    return questions


def medquad_inputs(path):
    with ZipFile(path) as archive:
        inner, = [name for name in archive.namelist() if name.endswith("QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip")]
        with ZipFile(io.BytesIO(archive.read(inner))) as test_archive:
            csv_name, = [n for n in test_archive.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX/")]
            qrel_name, = [n for n in test_archive.namelist() if "All-qrels_" in n and not n.startswith("__MACOSX/")]
            content = test_archive.read(csv_name).decode("utf-8-sig")
            answers = {row["AnswerID"]: row["Answer"] for row in csv.DictReader(io.StringIO(content, newline=""))
                       if row["AnswerID"] and row["Answer"]}
            qrels = defaultdict(dict)
            for line in test_archive.read(qrel_name).decode("utf-8-sig").splitlines():
                if line.strip():
                    qid, grade, answer_id = line.split()
                    qrels[qid][answer_id] = int(grade.split("-", 1)[0])
        references = {}
        for name in sorted(archive.namelist()):
            if "/4_MPlus_Health_Topics_QA/" not in name or not name.endswith(".xml"):
                continue
            document = ET.fromstring(archive.read(name))
            focus = document.findtext("Focus", "").strip()
            origin = document.attrib.get("url", "")
            for topic, (title, slug) in MEDQUAD_TOPICS.items():
                if focus.casefold() == title.casefold() and origin in {
                    f"https://www.nlm.nih.gov/medlineplus/{slug}", f"https://medlineplus.gov/{slug}"
                }:
                    references[topic] = {"url": f"https://medlineplus.gov/{slug}",
                                         "title": title, "medquad_document": name}
    if not answers or not qrels or not references:
        raise ValueError("MedQuAD is missing expected evaluation files or topic links")
    return answers, qrels, references


def retrieval_metrics(vectorizer, matrix, id_to_index, questions, qrels):
    # Evaluate ranking inside the official judged candidate set of each query.
    ndcg, reciprocal_rank, recall = [], [], []
    excluded = Counter()
    for qid, judged in sorted(qrels.items()):
        if qid not in questions:
            excluded["missing_question"] += 1
            continue
        candidates = sorted(answer for answer in judged if answer in id_to_index)
        grades = np.asarray([judged[answer] for answer in candidates])
        if not len(candidates) or not np.any(grades >= 3):
            excluded["no_relevant_indexed_answer"] += 1
            continue
        query = vectorizer.transform([questions[qid]])
        indices = [id_to_index[answer] for answer in candidates]
        scores = (matrix[indices] @ query.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")
        ranked = grades[order]
        ideal = np.sort(grades)[::-1][:5]
        top = ranked[:5]
        discounts = np.log2(np.arange(2, len(top) + 2))
        ndcg.append(float(np.sum((2.0 ** (top - 1) - 1) / discounts) /
                          np.sum((2.0 ** (ideal - 1) - 1) / discounts)))
        first = int(np.flatnonzero(ranked >= 3)[0]) + 1
        reciprocal_rank.append(1 / first)
        recall.append(float(np.sum(top >= 3) / np.sum(grades >= 3)))
    if not ndcg:
        raise ValueError("No judged LiveQA query has a relevant MedQuAD candidate")
    return {"queries_scored": len(ndcg), "judged_queries": len(qrels),
            "excluded_queries": dict(excluded),
            "ndcg_at_5": float(np.mean(ndcg)), "mrr": float(np.mean(reciprocal_rank)),
            "recall_at_5": float(np.mean(recall))}


def train_retrieval(output, path, questions_path):
    answers, qrels, references = medquad_inputs(path)
    questions = liveqa_questions(questions_path)
    ids = sorted(answers)
    indices = {identifier: index for index, identifier in enumerate(ids)}
    documents = [answers[identifier][:6000] for identifier in ids]
    results = {}
    vectorizers = {}
    for name, analyzer, grams in (("word_tfidf", "word", (1, 2)), ("char_tfidf", "char_wb", (3, 4))):
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=2, max_features=60000, dtype=np.float32)
        matrix = vectorizer.fit_transform(documents)
        results[name] = retrieval_metrics(vectorizer, matrix, indices, questions, qrels)
        vectorizers[name] = {"vectorizer": vectorizer, "matrix": matrix}
        print(f"[medquad] {name} nDCG@5={results[name]['ndcg_at_5']:.4f} "
              f"({results[name]['queries_scored']} queries)", flush=True)
    artifact = output / "medquad_retrieval.joblib"
    with atomic_output(artifact) as temporary:
        joblib.dump({"task": "medquad_judged_candidates_v1", "answer_ids": ids, "indexes": vectorizers}, temporary, compress=3)
    hashes = source_hashes([path, questions_path])
    save_json(output / "medquad_references.json", {"source": MEDQUAD_SOURCE, "topics": references})
    return {"source": MEDQUAD_SOURCE, "questions_source": LIVEQA_SOURCE, "input_sha256": hashes,
            "protocol": "rerank each query's judged candidates; grades 3 or 4 count as relevant",
            "index_fitting": "TF-IDF vocabulary fitted on answer documents only",
            "unique_indexed_answers": len(ids), "judgments": sum(len(a) for a in qrels.values()),
            "available_queries": len(questions), "results": results, "reference_topics": sorted(references),
            "artifact": artifact.name}


def audit_vibiomir(query_path, links_path):
    from chatbot import chat_intent, mentioned_topics

    intents, topics = Counter(), Counter()
    queries = matched = 0
    for row in parquet_rows(query_path, ["id", "query"]):
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise ValueError("ViBioMIR contains an empty query")
        queries += 1
        intents[chat_intent(row["query"])] += 1
        recognized = mentioned_topics(row["query"])
        if recognized:
            matched += 1
            topics.update(topic["id"] for topic in recognized)
    links = invalid = 0
    hosts = Counter()
    for row in parquet_rows(links_path, ["id", "url"]):
        links += 1
        url = row["url"]
        try:
            parsed = urlsplit(url) if isinstance(url, str) else None
        except ValueError:
            parsed = None
        if not parsed or parsed.scheme not in {"http", "https"} or not parsed.hostname:
            invalid += 1
        else:
            hosts[parsed.hostname] += 1
    if queries != 1200 or links != 1220598:
        raise ValueError(f"Unexpected ViBioMIR release counts: queries={queries}, URLs={links}")
    print(f"[vibiomir] {queries} queries, {links} links, {matched} queries match current topics", flush=True)
    return {"source": VIBIOMIR_SOURCE, "license": "CC-BY-NC-4.0", "input_sha256": source_hashes([query_path, links_path]),
            "scope": "query coverage and URL audit", "queries": queries, "links": links, "invalid_urls": invalid,
            "top_hosts": dict(hosts.most_common(15)), "rule_intent_counts": dict(intents),
            "queries_matching_current_topics": matched, "matched_topics": dict(topics),
            "matched_topic_fraction": matched / queries, "retrieval_relevance_labels": "not_in_supplied_files"}


def run_extensions(output_dir=EXTENSIONS):
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    output = Path(output_dir).resolve()
    ner_paths = {s: input_file("vietmed_ner", f"{s}-00000-of-00001.parquet") for s in ("train", "validation", "test")}
    medquad = input_file("medquad", "MedQuAD-master.zip")
    liveqa = input_file("liveqa2017", LIVEQA_FILE)
    query = input_file("vibiomir", "query.parquet")
    links = input_file("vibiomir", "links_corpus_vi_en_zh.parquet")
    with threadpool_limits(limits=2):
        report = {"ner": train_vietmed(output, ner_paths),
                  "retrieval": train_retrieval(output, medquad, liveqa),
                  "vibiomir": audit_vibiomir(query, links)}
    report["run"] = {"started_at_utc": started.isoformat(), "device": "CPU", "system": platform.system(),
                     "elapsed_seconds": round(time.perf_counter() - clock, 3), "seed": SEED,
                     "python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "code_sha256": source_hashes(ROOT / name for name in (
                         "train.py", "extension_training.py", "scripts/read_parquet.mjs", "knowledge_base.py",
                         "chatbot.py", "nlp.py", "knowledge_base/patient_guidance.json"))}
    save_json(output / "extensions.json", report)
    return report
