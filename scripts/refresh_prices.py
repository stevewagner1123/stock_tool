"""Scheduled price refresh — the cron-able version of the ↻ buttons.

    python scripts/refresh_prices.py [--dry-run] [--lookback DAYS] [--sleep S]

Pulls daily closes for every ticker that appears in `decisions` or still
has open shares in `lots`, plus SPY (the benchmark) and ^VIX (so snapshot
repair and vol context have a local history). Writes ONLY the `prices`
table — automation never touches `decisions` (Phase 7 non-goal, enforced
by simply not importing anything that could).

Design notes, in the repo's own terms:
* IDEMPOTENT: marketdata.refresh_prices upserts on (ticker, on_date), and
  re-fetching history is legitimate anyway — adj_close is a moving target
  (the Phase 2 lesson).
* FULL HISTORY by default: a dividend rescales all earlier adj_close
  values, so refreshing only a recent window would leave older rows on a
  stale scale. See marketdata.full_history_lookback.
* RATE-LIMIT AWARE: yfinance scrapes Yahoo; a polite pause between
  tickers (--sleep, default 1s) keeps a nightly cron from looking like
  abuse. Failures are per-ticker and logged, never fatal to the run.
* --dry-run prints the plan and writes nothing — run it once after
  editing your crontab and you'll never debug a 2am surprise.

Exit code: 0 if every ticker refreshed, 1 if any failed (so cron's
MAILTO — or a wrapper — can tell a good night from a bad one).
"""

from __future__ import annotations
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocktool import marketdata           # noqa: E402
from stocktool.db import init_db           # noqa: E402


def gather_tickers(con) -> list[str]:
    """Everything the ledger has ever touched + open lots + benchmarks.
    Decisions matter even when closed: counterfactual grading keeps
    reading prices for tickers you exited long ago."""
    decided = {r["ticker"] for r in
               con.execute("SELECT DISTINCT ticker FROM decisions")}
    open_ = {r["ticker"] for r in con.execute(
        "SELECT DISTINCT ticker FROM lots WHERE remaining_qty > 1e-9")}
    return sorted(decided | open_ | {"SPY", "^VIX"})


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be fetched; write nothing")
    ap.add_argument("--lookback", type=int, default=None,
                    help="calendar days of history per ticker (default: "
                         "back to the first decision or cached price; a "
                         "shorter window can leave stale adj_close rows)")
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="pause between tickers, seconds (default 1.0)")
    args = ap.parse_args()

    con = init_db()
    tickers = gather_tickers(con)
    lookback = (args.lookback if args.lookback is not None
                else marketdata.full_history_lookback(con))
    log(f"{len(tickers)} tickers in scope: {', '.join(tickers)}")

    if args.dry_run:
        log(f"dry run — would fetch {lookback} days each, "
            f"{args.sleep}s apart. Nothing written.")
        return 0

    total_rows, failed = 0, []
    for i, t in enumerate(tickers):
        if i:
            time.sleep(args.sleep)
        rep = marketdata.refresh_prices(con, [t],
                                        lookback_days=lookback)
        total_rows += rep["rows"]
        if t in rep["failed"]:
            failed.append(t)
            log(f"  {t}: FAILED (network/symbol) — cache left as-was")
        else:
            log(f"  {t}: {rep['rows']} rows upserted")
    log(f"done — {total_rows} rows across {len(tickers) - len(failed)} "
        f"tickers" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
