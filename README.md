# Stock Decision Tracker

A local-first tool for grading your own investment *decisions* — not just
tracking positions. Logs what you believed at decision time (conviction,
thesis, context), computes true realized returns via FIFO lot matching, and
— its distinguishing idea — grades every sell against **where the proceeds
actually went** (another position, cash, or out of the market entirely),
instead of judging decisions in a vacuum.

Everything runs locally. No accounts, no server, no personal data in this repo.

## Code vs. data (read this before pushing anything)

| | Lives where | In git? |
|---|---|---|
| Code (`stocktool/`, `scripts/`) | this repo | ✅ |
| Your ledger (`data/tracker.db`), spreadsheets, exports | `data/` (or `$STOCKTOOL_DATA`) | ❌ gitignored |

`.gitignore` excludes `data/`, `*.db`, `*.xlsx`, `*.csv`. Set the
`STOCKTOOL_DATA` env var to keep your ledger anywhere you like (e.g. a
synced folder).

## Quick start

```bash
pip install -r requirements.txt   # one file covers everything

# Option A: try it with fictional data
python scripts/seed_demo.py

# Option B: import your own spreadsheet export (one-time)
python scripts/migrate_sheet.py /path/to/your_export.xlsx

# Rebuild lots/closures and print the ledger report
python scripts/verify.py

pytest tests/ -v                  # 108 passed
streamlit run app.py              # the UI
```

## Layout

```
stocktool/               the library (pure logic — no UI imports allowed here)
  config.py              resolves the data directory; the ONLY place paths live
  db.py                  sqlite3 helpers
  schema.sql             data model + embedded learning notes (start here)
  lotmatch.py            FIFO matching engine
  entry.py               append-only decision recorder
  links.py               proceeds-link review engine
  marketdata.py          yfinance price cache + decision-time snapshots
  returns.py             TWR, XIRR, drawdown, Sharpe±SE — from first principles
  counterfactual.py      alpha vs SPY, sell grading, rotation scorecard
  ols.py                 hand-rolled OLS, robust SEs, Student-t, Welch's test
  hypotheses.py          dataset builder + regression runner + hypothesis tester
  factors.py             Fama-French 3-factor cache + per-trade loadings
  screener.py            candidate profiler (at-entry features only, enforced)
  options_math.py        Black-Scholes, Greeks, IV solver, expected move — by hand
  optionsdata.py         option-chain cache, realized vol, term structure, earnings
  options_journal.py     options paper-trade journal (paper-only, by construction)
app.py                   Streamlit UI (disposable glue; no logic lives here)
scripts/                 runnable entry points
  migrate_sheet.py       one-time xlsx import (personal; takes a path argument)
  seed_demo.py           fictional ledger for demos/tests
  verify.py              reconciliation & realized-P&L report
  refresh_prices.py      cron-able daily price refresh (idempotent, --dry-run)
  capture_snapshot.py    cron-able same-day snapshot repair (--dry-run)
  backup_db.py           timestamped SQLite backups with retention (--dry-run)
tests/
  test_ledger.py         entry, links, marketdata (network stubbed)
  test_performance.py    returns & counterfactual, hand-computable prices
  test_statistics.py     OLS & hypotheses, cross-checked vs statsmodels/scipy
  test_factors.py        factor parser & loadings, betas known by construction
  test_screener.py       refusal rules + prediction SEs vs statsmodels
  test_options_math.py   Black-Scholes vs Hull/finite-differences/py_vollib
  test_options_data.py   RV, quote filtering, term structure, paper journal
.github/workflows/       CI: the pytest suite on push/PR (synthetic data only)
docs/PHASES.md           build history — what each phase shipped & taught
data/                    YOUR state — gitignored, never committed
```

## Design rules (enforced by review, learned by reading)

1. **Decisions are append-only truth; everything else is derived.**
   Lots and closures can always be rebuilt by replaying the log.
2. **Engines never import Streamlit.** UI comes and goes; logic is forever.
3. **No fabricated numbers.** Unknown cost basis stays unknown and is
   excluded from return math, not guessed.
4. **Forced sells are graded on timing only** — needing cash isn't a bad
   call, and stats that pretend otherwise are lies.
5. **The options module analyzes and paper-trades, never executes.**
   No brokerage APIs, no order paths, no recommendations — by charter.

## Running the automation

Two cron-able scripts keep the caches fresh, and one keeps you backed up.
All three take `--dry-run`, write only derived tables (`prices`,
`snapshots`) or backup files — never `decisions` — and log what they did:

```bash
python scripts/refresh_prices.py     # daily closes for every ledger ticker + SPY + ^VIX
python scripts/capture_snapshot.py   # repair TODAY's missing decision snapshots
python scripts/backup_db.py          # timestamped safe copy, keeps last 10
```

Example crontab (`crontab -e`) for a machine that's on in the evenings —
paths absolute, because cron's environment is nobody's shell:

```cron
# m  h    dom mon dow  command
30   18   *   *   1-5  cd /path/to/stock_tool && /path/to/python scripts/refresh_prices.py >> data/refresh.log 2>&1
45   18   *   *   1-5  cd /path/to/stock_tool && /path/to/python scripts/capture_snapshot.py >> data/refresh.log 2>&1
0    19   *   *   *    cd /path/to/stock_tool && /path/to/python scripts/backup_db.py >> data/refresh.log 2>&1
```

(Windows: the same three commands as Task Scheduler actions.)

**Why not GitHub Actions for the refresh?** Actions can't write to the
`data/` directory on your machine — there's nothing for a cloud runner to
refresh in a local-first tool. CI here runs only the test suite
(`.github/workflows/tests.yml`), which touches zero personal data. If you
fork this repo, that workflow runs your tests on push out of the box;
your data automation stays on your machine, in cron.

### Backups & restore

`scripts/backup_db.py` uses SQLite's `.backup()` API (read-consistent
even if the app is mid-write — a plain file copy is not) and writes
`tracker-YYYYMMDD-HHMMSS.db` files to `$STOCKTOOL_BACKUPS`, defaulting to
`data/backups/`, keeping the newest `--keep` (default 10).

**To restore**: stop the app, then

```bash
cp data/backups/tracker-<stamp>.db data/tracker.db
```

and restart. The DB is the entire state — nothing else to restore.

## Roadmap

- **Phase 1 ✅** schema, FIFO lot matching, reconciliation
- **Phase 2 ✅** Streamlit UI — decision entry with market-snapshot capture,
  proceeds-link review, yfinance price refresh
- **Phase 3 ✅** performance (TWR/XIRR/Sharpe) + counterfactual & rotation scorecards
- **Phase 4 ✅** decision-factor regression with honest uncertainty
- **Phase 5 ✅** Fama-French factor loadings per trade + a screener that
  interrogates your own history before you trade (at-entry features only;
  describes, never recommends)
- **Phase 6 ✅** options analytics — hand-built Black-Scholes + Greeks,
  IV/RV, term structure, expected move vs the ticker's own earnings
  history, and a paper-trade journal graded on P&L *and* IV crush
- **Phase 7 ✅** automation & polish — cron-able refresh/snapshot/backup
  scripts, CI test workflow, error-handling audit

The full story of what each phase shipped and taught: [docs/PHASES.md](docs/PHASES.md).

*Not financial advice; this is a decision-journaling and analysis tool.*
