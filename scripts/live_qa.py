"""Shared Phase 5.2 QA credential intake and bounded spending ledger."""

import getpass
import json
import os
from pathlib import Path
import sqlite3
import sys
import warnings

from environment import load_environment


ROOT = Path("artifacts/phase5_2")
CREDENTIALS = ("GROQ_API_KEY", "OPENROUTER_API_KEY", "TOKENROUTER_API_KEY",
               "GITHUB_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")


def credentials(prompt=False, names=CREDENTIALS):
    load_environment()
    names = set(names)
    missing = {name for name in names if not os.getenv(name, "").strip()}
    if prompt and missing:
        if not sys.stdin.isatty():
            raise SystemExit("Cần terminal có chế độ nhập ẩn để nạp credential.")
        print("Thiếu cấu hình cho " + ", ".join(sorted(missing)), flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                data = json.loads(getpass.getpass("Nhập JSON credential (ẩn): "))
            except (ValueError, getpass.GetPassWarning):
                raise SystemExit("Đầu vào che ký tự không hợp lệ.") from None
        if not isinstance(data, dict) or data.keys() - names or any(type(value) is not str for value in data.values()):
            raise SystemExit("Tên cấu hình hoặc định dạng credential không hợp lệ.")
        os.environ.update({key: data[key].strip() for key in data.keys() & missing if data[key].strip()})
    return {name: os.getenv(name, "").strip() for name in names}


def write_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)


class CompletionBudget:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS booked (
                model TEXT, provider TEXT, stage TEXT, estimated_upper_usd REAL
            )""")

    def reserve(self, candidate, body, stage):
        # A conservative bound for short, UTF-8 text prompts, including schema and framing.
        input_ceiling = 2 * len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + 256
        output_ceiling = body.get("max_completion_tokens", body.get("max_tokens", 0))
        ceiling = (candidate.input_per_million * input_ceiling
                   + candidate.output_per_million * output_ceiling) / 1000000
        with sqlite3.connect(self.path, timeout=1) as db:
            db.execute("BEGIN IMMEDIATE")
            count, = db.execute("SELECT COUNT(*) FROM booked WHERE model=?", (candidate.model,)).fetchone()
            spent, = db.execute("SELECT COALESCE(SUM(estimated_upper_usd), 0) FROM booked").fetchone()
            if count >= 20 or spent + ceiling > 2:
                return False
            db.execute("INSERT INTO booked VALUES (?, ?, ?, ?)",
                       (candidate.model, candidate.provider, stage, ceiling))
        return True

    def snapshot(self):
        with sqlite3.connect(self.path) as db:
            rows = db.execute("""SELECT model, provider, COUNT(*), SUM(estimated_upper_usd)
                              FROM booked GROUP BY model, provider ORDER BY provider, model""").fetchall()
        return {"calls": sum(row[2] for row in rows),
                "estimated_upper_usd": round(sum(row[3] for row in rows), 8),
                "by_model": [{"model": model, "provider": provider, "reserved": n, "estimated_upper_usd": round(usd, 8)}
                             for model, provider, n, usd in rows]}
