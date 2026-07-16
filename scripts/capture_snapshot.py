"""Snapshot safety net — repair TODAY's missing decision snapshots.

    python scripts/capture_snapshot.py [--dry-run]

entry.record_decision() already snapshots every decision at write time
(Phase 2's "one INSERT, zero regrets"), but the fetch is best-effort: if
Yahoo was down when you logged, the row exists with NULLs. Those NULLs are
honest — and, uniquely, they are repairable *today*: SPY/VIX/momentum for
a same-day decision are still the values the snapshot was supposed to
freeze. Tomorrow they aren't (a backfilled VIX is a different day's fear),
which is why this script REFUSES to touch anything but today's rows —
run it from an evening cron and the gap Phase 1 documented stays closed
going forward, without ever fabricating history.

Writes ONLY the `snapshots` table. `decisions` is append-only truth and
no automation script gets an opinion about it.
"""

from __future__ import annotations
import argparse
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocktool import marketdata           # noqa: E402
from stocktool.db import init_db           # noqa: E402

SNAP_COLS = ("spy_close", "vix_close", "mom_30d", "mom_90d",
             "pct_off_52w_high")


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def todays_gaps(con) -> list:
    """Real decisions logged today whose snapshot row is missing or
    entirely NULL (an all-NULL row is Phase 2's recorded 'we tried' —
    exactly the repairable case)."""
    null_check = " AND ".join(f"s.{c} IS NULL" for c in SNAP_COLS)
    return con.execute(
        f"""SELECT d.id, d.ticker FROM decisions d
            LEFT JOIN snapshots s ON s.decision_id = d.id
            WHERE d.decided_on = ? AND d.is_real = 1
              AND (s.decision_id IS NULL OR ({null_check}))
            ORDER BY d.id""",
        (date.today().isoformat(),)).fetchall()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be captured; write nothing")
    args = ap.parse_args()

    con = init_db()
    gaps = todays_gaps(con)
    if not gaps:
        log("no snapshot gaps for today — nothing to do.")
        return 0
    log(f"{len(gaps)} of today's decisions lack a snapshot: "
        + ", ".join(f"#{r['id']} {r['ticker']}" for r in gaps))
    if args.dry_run:
        log("dry run — nothing written.")
        return 0

    repaired, still_null = 0, 0
    for r in gaps:
        snap = marketdata.compute_snapshot(r["ticker"])
        marketdata.save_snapshot(con, r["id"], snap)
        if any(snap.get(c) is not None for c in SNAP_COLS):
            repaired += 1
            log(f"  #{r['id']} {r['ticker']}: captured")
        else:
            still_null += 1   # row written anyway: a recorded 'we tried'
            log(f"  #{r['id']} {r['ticker']}: fetch failed — row stays "
                "NULL (repairable until midnight)")
    log(f"done — {repaired} repaired, {still_null} still pending.")
    return 0 if still_null == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
