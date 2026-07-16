"""Where does personal data live? This module is the ONLY place that knows.

THE PATTERN (worth internalizing — every serious open-source app does this)
---------------------------------------------------------------------------
Code and state are different things:

  * CODE  -> versioned, public, identical for every user (this repo)
  * STATE -> personal, private, lives OUTSIDE version control (data/)

The repo ships the machinery; each user's data/ directory holds their
ledger. .gitignore guarantees data/ never reaches GitHub, so you can push
freely without ever leaking a trade.

Resolution order for the data directory:
  1. STOCKTOOL_DATA environment variable, if set
     (lets you keep data in Dropbox/iCloud, or point tests at a temp dir)
  2. ./data relative to the repo root (the default; gitignored)

Nothing else in the codebase constructs a data path. If any other module
ever hardcodes one, that's a bug.
"""

from __future__ import annotations
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("STOCKTOOL_DATA", REPO_ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "tracker.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# Backups live under the data dir by default (so they're gitignored with
# it) but can point anywhere — e.g. a different physical disk, which is
# the whole point of a backup. Same resolution pattern as DATA_DIR:
# env var first, sensible default second, nothing hardcoded elsewhere.
BACKUP_DIR = Path(os.environ.get("STOCKTOOL_BACKUPS", DATA_DIR / "backups"))
