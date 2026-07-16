"""Timestamped SQLite backups with retention.

    python scripts/backup_db.py [--keep N] [--dest DIR] [--dry-run]

WHY sqlite3's .backup() AND NOT shutil.copy: a file copy of a database
that's mid-write (the Streamlit app is open, a refresh script is running)
can capture a torn page — a backup that LOOKS fine until the day you
restore it. The backup API takes a read-consistent snapshot through
SQLite itself, safe against concurrent writers. Same honesty rule as
everywhere else in this repo: a backup that might be silently corrupt is
worse than no backup, because it retires your caution.

Destination resolves through config.py (the only path authority):
STOCKTOOL_BACKUPS env var, else <data dir>/backups — gitignored either
way. --dest overrides for one-off copies to, say, an external drive.

RETENTION: keeps the newest --keep (default 10) files matching
tracker-*.db in the destination and deletes the rest — oldest first,
only files this script's own naming pattern produced.

Restore procedure (also in README): stop the app, copy the chosen
tracker-<stamp>.db over data/tracker.db, restart. Nothing else to do —
the DB is the entire state.
"""

from __future__ import annotations
import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocktool.config import BACKUP_DIR, DB_PATH   # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", type=int, default=10,
                    help="how many backups to retain (default 10)")
    ap.add_argument("--dest", type=Path, default=BACKUP_DIR,
                    help="backup directory (default: $STOCKTOOL_BACKUPS "
                         "or <data dir>/backups)")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would happen; write and delete nothing")
    args = ap.parse_args()

    if not DB_PATH.exists():
        log(f"no database at {DB_PATH} — nothing to back up.")
        return 1
    if args.keep < 1:
        log("--keep must be at least 1 (a retention of zero backups is "
            "just deletion with extra steps).")
        return 1

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest_file = args.dest / f"tracker-{stamp}.db"
    if dest_file.exists():
        # Same-second rerun. Overwriting silently would make the retention
        # count lie; refusing costs nothing (the existing file IS this
        # second's backup).
        log(f"{dest_file.name} already exists — a backup from this exact "
            "second. Nothing done.")
        return 0
    existing = sorted(args.dest.glob("tracker-*.db")) if args.dest.exists() \
        else []
    # newest-first after adding the one we're about to write
    doomed = ([] if len(existing) + 1 <= args.keep
              else existing[:len(existing) + 1 - args.keep])

    if args.dry_run:
        log(f"dry run — would back up {DB_PATH} -> {dest_file}")
        log(f"retention {args.keep}: {len(existing)} existing"
            + (", would delete " + ", ".join(p.name for p in doomed)
               if doomed else ", nothing to prune"))
        return 0

    args.dest.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(DB_PATH)
    dst = sqlite3.connect(dest_file)
    try:
        src.backup(dst)          # read-consistent, writer-safe snapshot
    finally:
        dst.close()
        src.close()
    size_mb = dest_file.stat().st_size / 1e6
    log(f"backed up {DB_PATH.name} -> {dest_file} ({size_mb:.1f} MB)")

    for p in doomed:
        p.unlink()
        log(f"pruned {p.name} (retention {args.keep})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
