"""Read and validate the three independent sources used in plan C."""
import ast
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
SEED = 42
DDX_CAPS = {"train": 400, "validation": 100, "test": 100}
DDX_SPLITS = {
    "train": "release_train_patients",
    "validation": "release_validate_patients",
    "test": "release_test_patients",
}
DDX_SOURCE = "https://doi.org/10.6084/m9.figshare.22687585.v2"
# Keys are pathology labels from the English v2 dictionary. The displayed
# diagnoses use the same scope as the corresponding existing guidance.
DEMO_LABELS = {
    "Influenza": ("influenza", "Cúm"),
    "Bronchitis": ("bronchitis", "Viêm phế quản"),
    "Viral pharyngitis": ("pharyngitis", "Viêm họng do virus"),
    "GERD": ("gerd", "Trào ngược dạ dày thực quản"),
}


@dataclass
class Case:
    row_id: str
    group: str
    features: dict
    label: str | tuple
    partial: dict | None = None
    dialogue: dict | None = None


@dataclass
class Dataset:
    id: str
    splits: dict
    audit: dict


def read_manifest():
    return json.loads((ROOT / "data/datasets.json").read_text("utf-8"))


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def ddx_archive():
    for name in ("ddxplus-v2.zip", "ddxplus.zip"):
        path = RAW / name
        if path.is_file():
            return path
    raise FileNotFoundError("Đặt ZIP DDXPlus English vào data/raw/ddxplus-v2.zip.")


def source_paths(dataset_id):
    if dataset_id == "ddxplus":
        return [ddx_archive(), ROOT / "data/ddxplus_vi.json"]
    if dataset_id == "acute_inflammations":
        folder = RAW / dataset_id
        return [folder / "diagnosis.data", folder / "diagnosis.names"]
    if dataset_id == "early_diabetes":
        return [RAW / dataset_id / "diabetes_data_upload.csv"]
    raise ValueError(f"Unknown dataset: {dataset_id}")


def ddx_mapping(evidences):
    mapping = json.loads((ROOT / "data/ddxplus_vi.json").read_text("utf-8"))
    token_to_symptom = {}
    for entry in mapping["evidences"]:
        token = entry["token"]
        code, _, value = token.partition("_@_")
        record = evidences[code]
        if record["is_antecedent"] or record["question_en"] != entry["question_en"]:
            raise ValueError(f"DDXPlus dictionary changed for {token}")
        if value:
            meaning = record["value_meaning"][value]["en"]
            if meaning != entry["value_en"]:
                raise ValueError(f"DDXPlus value changed for {token}")
        elif record["data_type"] != "B":
            raise ValueError(f"Expected binary DDXPlus evidence: {token}")
        if token in token_to_symptom:
            raise ValueError(f"Duplicate DDXPlus map token: {token}")
        token_to_symptom[token] = entry["symptom"]
    return token_to_symptom


@contextmanager
def ddx_rows(outer, stem):
    # Outer release stores each split ZIP without compression. Open the nested
    # member directly. The published inner CSV has an extensionless name.
    with outer.open(stem + ".zip") as packed, zipfile.ZipFile(packed) as split:
        members = [item for item in split.infolist() if not item.is_dir()]
        if len(members) != 1 or Path(members[0].filename).stem != stem:
            raise ValueError(f"Unexpected DDXPlus split members: {stem}")
        with split.open(members[0]) as stream, io.TextIOWrapper(stream, encoding="utf-8-sig") as text:
            reader = csv.DictReader(text)
            required = {"AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing DDXPlus columns: {stem}")
            yield reader


def ddx_features(row, evidences, mapping):
    tokens = ast.literal_eval(row["EVIDENCES"])
    if not isinstance(tokens, list) or not tokens or any(not isinstance(t, str) for t in tokens):
        raise ValueError("Invalid DDXPlus evidence list")
    features = {}
    projected = {}
    for token in set(tokens):
        code, _, value = token.partition("_@_")
        evidence = evidences[code]
        if value and str(evidence["default_value"]) == value:
            continue
        if token in mapping:
            name = "symptom:" + mapping[token]
            features[name] = 1
            projected[name] = 1
        else:
            features["evidence:" + token] = 1
    # Use only a few known findings to simulate the facts available in chat.
    # Put the official opening finding first when it is in the Vietnamese map.
    first = "symptom:" + mapping.get(row["INITIAL_EVIDENCE"], "")
    ordered = sorted(projected, key=lambda key: (key != first, fingerprint((sorted(tokens), key))))
    partial = {key: 1 for key in ordered[:3]}
    return features, projected, partial, sorted(tokens)


def read_ddxplus():
    path = ddx_archive()
    splits = {}
    stats = {}
    groups = set()
    retained_labels = None
    with zipfile.ZipFile(path) as outer:
        evidences = json.loads(outer.read("release_evidences.json"))
        conditions = json.loads(outer.read("release_conditions.json"))
        if len(evidences) != 223 or len(conditions) != 49:
            raise ValueError("Expected 223 evidence definitions and 49 DDXPlus labels")
        mapping = ddx_mapping(evidences)
        for offset, (split, stem) in enumerate(DDX_SPLITS.items()):
            rng = random.Random(SEED + offset)
            samples = defaultdict(list)
            adult_counts = Counter()
            total = 0
            with ddx_rows(outer, stem) as reader:
                for total, row in enumerate(reader, 1):
                    age = int(row["AGE"])
                    label = row["PATHOLOGY"]
                    if age < 0 or age > 120 or label not in conditions or row["SEX"] not in {"M", "F"}:
                        raise ValueError(f"Invalid DDXPlus row {split}/{total}")
                    if age < 18:
                        continue
                    adult_counts[label] += 1
                    bucket = samples[label]
                    limit = DDX_CAPS[split]
                    if len(bucket) < limit:
                        bucket.append((total, row))
                    else:
                        index = rng.randrange(adult_counts[label])
                        if index < limit:
                            bucket[index] = (total, row)
            if split == "train":
                retained_labels = {label for label, count in adult_counts.items() if count >= 20}
            cases = []
            duplicates = 0
            for label in sorted(retained_labels):
                for index, row in sorted(samples.get(label, [])):
                    features, projected, partial, tokens = ddx_features(row, evidences, mapping)
                    group = fingerprint([int(row["AGE"]), row["SEX"], tokens])
                    if group in groups:
                        duplicates += 1
                        continue
                    groups.add(group)
                    cases.append(Case(f"{split}:{index}", group, features, label, partial, projected))
            splits[split] = cases
            stats[split] = {"source_rows": total, "adult_rows_by_label": dict(adult_counts),
                            "retained_rows": len(cases), "dropped_repeated_groups": duplicates}
    if any(not cases for cases in splits.values()):
        raise ValueError("DDXPlus needs three nonempty official splits")
    train_labels = {case.label for case in splits["train"]}
    if len(train_labels) < 3 or any(case.label not in train_labels for part in splits.values() for case in part):
        raise ValueError("DDXPlus split has unsupported labels")
    for split, cases in splits.items():
        stats[split]["sample_sha256"] = fingerprint([case.row_id for case in cases])
        stats[split]["labels"] = dict(Counter(case.label for case in cases))
    return Dataset("ddxplus", splits, {
        "source": DDX_SOURCE, "archive": path.name, "scope": "adult_synthetic",
        "minimum_train_adult_rows_per_label": 20,
        "sampling": {"seed": SEED, "per_label_cap": DDX_CAPS, "splits": stats},
        "mapped_symptoms": sorted(set(mapping.values())),
        "target": "PATHOLOGY",
        "features": "positive evidence tokens, with a fixed Vietnamese symptom projection",
    })


def yes_no(value):
    value = value.strip().casefold()
    if value not in {"yes", "no"}:
        raise ValueError(f"Invalid binary field: {value}")
    return value


def ordered_number(name, value, lower, upper):
    # Fixed ordinal indicators retain the measured resolution. Every algorithm
    # gets the same representation, including Bernoulli Naive Bayes.
    if not lower <= value <= upper:
        raise ValueError(f"Invalid {name}: {value}")
    return {f"{name}_at_least_{cut}": 1 for cut in range(lower, value + 1)}


def make_tabular_dataset(dataset_id, rows, expected_count, target):
    if len(rows) != expected_count:
        raise ValueError(f"{dataset_id}: expected {expected_count} rows, found {len(rows)}")
    groups = defaultdict(set)
    for case in rows:
        groups[case.group].add(case.label)
    return Dataset(dataset_id, {"all": rows}, {
        "rows": len(rows), "unique_feature_groups": len(groups),
        "repeated_feature_rows": len(rows) - len(groups),
        "groups_with_conflicting_labels": sum(len(values) > 1 for values in groups.values()),
        "joint_label_counts": dict(Counter(str(case.label) for case in rows)),
        "target": target,
    })


def read_acute():
    path, description = source_paths("acute_inflammations")
    if "Acute Inflammations" not in description.read_text("utf-8-sig"):
        raise ValueError("Unexpected UCI Acute Inflammations documentation")
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    names = ("nausea", "lumbar_pain", "urine_pushing", "micturition_pains", "burning_urethra")
    rows = []
    for number, line in enumerate(raw.decode(encoding).splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 8:
            raise ValueError(f"Invalid UCI Acute Inflammations row {number}")
        temp = round(float(fields[0].replace(",", ".")) * 10)
        signs = [yes_no(value) for value in fields[1:6]]
        features = ordered_number("temperature_tenths", temp, 350, 420)
        features.update(zip(names, signs))
        label = tuple(int(yes_no(value) == "yes") for value in fields[6:])
        rows.append(Case(str(number), fingerprint([temp, signs]), features, label))
    return make_tabular_dataset("acute_inflammations", rows, 120, ["bladder_inflammation", "nephritis"])


def read_diabetes():
    path, = source_paths("early_diabetes")
    names = ("polyuria", "polydipsia", "sudden weight loss", "weakness", "polyphagia",
             "genital thrush", "visual blurring", "itching", "irritability", "delayed healing",
             "partial paresis", "muscle stiffness", "alopecia", "obesity")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = tuple(name.strip().casefold() for name in next(reader))
        if header != ("age", "gender", *names, "class"):
            raise ValueError("Unexpected UCI Early Stage Diabetes CSV header")
        for number, fields in enumerate(reader, 2):
            if len(fields) != 17:
                raise ValueError(f"Invalid UCI Early Stage Diabetes row {number}")
            age = int(fields[0])
            gender = fields[1].strip().casefold()
            label = fields[-1].strip().casefold()
            if gender not in {"male", "female"} or label not in {"positive", "negative"}:
                raise ValueError(f"Invalid UCI Early Stage Diabetes category at row {number}")
            signs = [yes_no(value) for value in fields[2:-1]]
            features = ordered_number("age", age, 0, 120)
            features["gender"] = gender
            features.update(zip(names, signs))
            rows.append(Case(str(number), fingerprint([age, gender, signs]), features, label))
    return make_tabular_dataset("early_diabetes", rows, 520, "class")


def load_dataset(dataset_id):
    readers = {"ddxplus": read_ddxplus, "acute_inflammations": read_acute, "early_diabetes": read_diabetes}
    spec = next(item for item in read_manifest()["datasets"] if item["id"] == dataset_id)
    paths = source_paths(dataset_id)
    hashes = {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in paths}
    pinned = spec.get("input_sha256", {})
    official = spec.get("official_input_sha256", {})
    for file, expected in pinned.items():
        if file in hashes and hashes[file] not in {expected, official.get(file)}:
            raise ValueError(f"Checksum differs from recorded dataset source: {file}")
    dataset = readers[dataset_id]()
    dataset.audit.update(source_url=spec["source_url"], license=spec["license_status"], input_sha256=hashes)
    return dataset
