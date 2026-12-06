"""Local SQLite state with opaque browser session IDs and bounded retention."""
from contextlib import contextmanager
import json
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
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def load(self, sid):
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
            row = db.execute("SELECT data FROM sessions WHERE id=?", (sid,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, sid, data, ttl=7200):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?)", (sid,json.dumps(data,ensure_ascii=False),time.time()+ttl))

    def delete(self, sid):
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE id=?", (sid,))

    def claim_tab(self, sid, tab):
        """Bind an existing legacy record once, even when two tabs first open together."""
        with self.connect() as db:
            bound = db.execute(
                "UPDATE sessions SET data=json_set(data,'$._tab_owner',?) WHERE id=? AND expires>? "
                "AND (json_extract(data,'$._tab_owner') IS NULL OR json_extract(data,'$._tab_owner')=?)",
                (tab, sid, time.time(), tab))
            return bound.rowcount == 1

