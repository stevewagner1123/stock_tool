"""Tiny database layer. Deliberately raw sqlite3 — no ORM — so you can see
every SQL statement the app runs. When this starts to feel repetitive
(around Phase 3), that pain is the correct moment to learn SQLAlchemy.

LEARNING NOTES
--------------
* Paths come from config.py, never hardcoded here — see that module for
  the code-vs-state pattern that makes this repo safely public.
* PRAGMA foreign_keys = ON is per-connection in SQLite. Forget it and FK
  violations silently succeed — a famous footgun.
* row_factory = sqlite3.Row lets you do row["ticker"] instead of row[1].
"""

from __future__ import annotations
import sqlite3
from pathlib import Path

from stocktool.config import DB_PATH, SCHEMA_PATH


def connect(db_path: Path = None) -> sqlite3.Connection:
    con = sqlite3.connect(db_path or DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db(db_path: Path = None) -> sqlite3.Connection:
    """Create tables if absent. Safe to call repeatedly (idempotent) —
    every CREATE in schema.sql uses IF NOT EXISTS."""
    con = connect(db_path)
    con.executescript(SCHEMA_PATH.read_text())
    # IF NOT EXISTS skips tables that already exist, so a column added to
    # schema.sql later never reaches an older tracker.db. Add it here.
    cols = {r["name"] for r in con.execute("PRAGMA table_info(proceeds_links)")}
    if "amount_estimated" not in cols:
        con.execute("""ALTER TABLE proceeds_links
                       ADD COLUMN amount_estimated INTEGER NOT NULL DEFAULT 0""")
    con.commit()
    return con
