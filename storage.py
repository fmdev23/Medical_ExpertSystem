"""Local SQLite state with opaque browser session IDs and bounded retention."""
from contextlib import contextmanager
from functools import cached_property
import json
import secrets
import sqlite3
import time
from pathlib import Path


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, data TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS local_settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    @cached_property
    def signing_key(self):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO local_settings VALUES('cookie_key', ?)", (secrets.token_hex(32),))
            return db.execute("SELECT value FROM local_settings WHERE key='cookie_key'").fetchone()[0]

    def snapshot(self, sid):
        """Return the state and a token for a conditional write across Flask workers."""
        with self.connect() as db:
            row = db.execute("SELECT data FROM sessions WHERE id=? AND expires>?", (sid, time.time())).fetchone()
        return (json.loads(row[0]), row[0]) if row else (None, None)

    def load(self, sid):
        data, _ = self.snapshot(sid)
        return None if data and data.get("_reset") else data

    def save_if_current(self, sid, data, expected, ttl=7200):
        now = time.time()
        encoded = json.dumps(data, ensure_ascii=False)
        with self.connect() as db:
            if expected is None:
                db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
                written = db.execute("INSERT OR IGNORE INTO sessions VALUES(?,?,?)", (sid, encoded, now + ttl))
            else:
                written = db.execute(
                    "UPDATE sessions SET data=?, expires=? WHERE id=? AND data=? AND expires>?",
                    (encoded, now + ttl, sid, expected, now))
            return written.rowcount == 1

    def save(self, sid, data, ttl=7200):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?)", (sid,json.dumps(data,ensure_ascii=False),time.time()+ttl))

    def delete(self, sid):
        with self.connect() as db:
            # Forget the case while rejecting writes that started before reset.
            db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?)",
                       (sid, '{"_reset":true}', time.time() + 7200))

    def claim_tab(self, sid, tab):
        """Bind an existing legacy record once, even when two tabs first open together."""
        with self.connect() as db:
            bound = db.execute(
                "UPDATE sessions SET data=json_set(data,'$._tab_owner',?) WHERE id=? AND expires>? "
                "AND json_extract(data,'$._reset') IS NULL "
                "AND (json_extract(data,'$._tab_owner') IS NULL OR json_extract(data,'$._tab_owner')=?)",
                (tab, sid, time.time(), tab))
            return bound.rowcount == 1

