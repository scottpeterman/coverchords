import json
import os
import sqlite3
from pathlib import Path

DATA = Path(os.environ.get("COVER_DATA", "./data")).resolve()

SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, artist TEXT, filename TEXT NOT NULL, sha TEXT UNIQUE NOT NULL,
  duration REAL, added REAL NOT NULL, status TEXT NOT NULL DEFAULT 'queued', todo TEXT NOT NULL,
  queued_at REAL, step TEXT, pct REAL, error TEXT, abort INTEGER NOT NULL DEFAULT 0,
  options TEXT NOT NULL DEFAULT '{}',      -- beat grid settings used by the chord step
  analysis TEXT, words TEXT,               -- machine output, replaced by a re-run
  lyrics TEXT, fixes TEXT NOT NULL DEFAULT '[]', view TEXT NOT NULL DEFAULT '{}'  -- the user's own work, never replaced
);
CREATE TABLE IF NOT EXISTS state (k TEXT PRIMARY KEY, v TEXT);
"""


def connect():
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DATA / "songs.db", timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def update(con, sid, **cols):
    vals = [json.dumps(v) if isinstance(v, (dict, list)) else v for v in cols.values()]
    con.execute(f"UPDATE songs SET {', '.join(k + '=?' for k in cols)} WHERE id=?", (*vals, sid))
    con.commit()


def folder(sid):
    return DATA / "songs" / str(sid)


def set_state(con, k, v):
    con.execute("INSERT INTO state VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))
    con.commit()


def get_state(con, k, default=None):
    r = con.execute("SELECT v FROM state WHERE k=?", (k,)).fetchone()
    return json.loads(r["v"]) if r else default
