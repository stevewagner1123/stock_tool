# CLAUDE.md — Stock Decision Tracker

This file orients Claude Code at the start of any session in this repo.
Read it before making changes. It captures decisions that are **settled**
(don't relitigate them) and state that's **in flux** (check before assuming).

## What this project is

A local-first tool to grade **investment decisions**, not just track
positions. The founding insight: a sell shouldn't be judged in a vacuum —
it should be judged against what the proceeds actually did next (bought
something else? sat in cash? left investing entirely?). Long-term arc:
decision ledger → performance metrics → regression testing of personal
theories → a screener → an options analyzer.

Equally load-bearing: **this is a learning project.** Each phase teaches
the underlying domain (SQL, market data quirks, finance theory, stats,
options math) by building it partly by hand before reaching for a
library. Every computed metric ships with an expandable "how this works"
panel (formula + intuition + failure mode) in the UI — that's a
requirement, not a nicety, and new metrics should follow the pattern.

**If a request would trade away the teaching value for convenience —
e.g. "just call `scipy.stats.linregress` instead of writing OLS by
hand" — flag the tradeoff instead of silently taking the shortcut.**

## Architecture decisions (settled — do not revisit without being asked)

- **Distribution model: clone-and-run, not hosted.** Public GitHub repo,
  code only. Each user runs it locally; no accounts, no multi-tenant
  server, no central data store.
- **Code vs. data split:** `stocktool/` (package), `scripts/`, `app.py`,
  `tests/` are versioned. `data/` (holds `tracker.db`) is gitignored.
  `stocktool/config.py` resolves the data path via `STOCKTOOL_DATA`,
  falling back to `./data` — the **only** place that constructs a data
  path. Never hardcode a data path anywhere else.
- **DB: SQLite, single-writer, single-user. UI: Streamlit.** Correct
  given clone-and-run — no multi-tenant auth problem, no SQLite
  concurrency problem. Don't introduce a server, ORM, or auth layer
  without being asked.
- **Engines never import Streamlit.** All logic (lot matching, links,
  market data, entry, returns, counterfactual grading, regression) is
  plain, unit-testable Python in `stocktool/`. `app.py` is disposable
  glue that reruns constantly under Streamlit's execution model —
  nothing with a decision in it lives there. This is enforced by
  `tests/`, which import `stocktool.*` modules directly with in-memory
  SQLite and never touch Streamlit.
- **`decisions` is append-only truth.** Everything else (`lots`,
  `closures`, `proceeds_links`, `snapshots`) is derived and
  reconstructible by replaying the log. No UPDATE/DELETE on `decisions`
  in application code. Typo correction, if it ever comes up, gets
  designed as a flagged amendment row, not a mutation.
- **No fabricated numbers, anywhere.** Unknown cost basis stays unknown
  and is excluded from return math, not guessed. Missing price coverage
  hides a chart/metric rather than rendering a wrong one. This is the
  single rule most likely to be violated by a well-intentioned shortcut
  — watch for it in code review.
- **Built vs. forked existing tools** (Ghostfolio/Wealthfolio): decided,
  build our own, borrowed their schema ideas. Not revisited.
- Stack: Python 3.12, SQLite, streamlit, yfinance, pandas, plotly,
  pytest, statsmodels (tests only, see Phase 4 below), py_vollib
  (tests only — the Black-Scholes reference, Phase 6).
- **The options module is analyzer/paper-journal only, permanently.**
  No brokerage APIs, no order paths, no real-money options rows, no
  recommendations. Refuse requests to add them; this is charter, not
  backlog.

## Repo layout (consolidated 2026-07-14; phases 6–7 added 2026-07-15)

```
stocktool/          library — NO Streamlit imports allowed, ever
  config.py          data + backup path resolution (the only place paths live)
  db.py              sqlite3 connection + init helpers, no ORM (on purpose)
  schema.sql          data model; the comments ARE documentation — read first
  lotmatch.py        FIFO lot-matching engine (rerunnable, replays decisions)
  links.py           proceeds-link review engine
  marketdata.py      yfinance price cache + decision-time snapshot capture
  entry.py           record_decision() — the append-only front door
  returns.py         return math from first principles (TWR, XIRR, Sharpe, Sortino)
  counterfactual.py  the grading engine — alpha vs SPY, sell grading, rotation scorecard
  ols.py             OLS + robust SEs + Student-t, all hand-rolled (Phase 4)
  hypotheses.py       dataset builder + regression runner + hypothesis tester (Phase 4)
  factors.py         Fama-French 3-factor fetch/cache + per-closure loadings (Phase 5)
  screener.py        candidate profiler — at-entry features ONLY, enforced (Phase 5)
  options_math.py    Black-Scholes + Greeks + IV solver, hand-rolled (Phase 6)
  optionsdata.py     option-chain cache, realized vol, term structure, earnings (Phase 6)
  options_journal.py options paper-trade journal — paper-only by construction (Phase 6)
scripts/
  migrate_sheet.py   one-time xlsx import (already run; kept for provenance)
  seed_demo.py       fictional demo ledger for public-repo users
  verify.py          reconciliation report
  refresh_prices.py  cron-able price refresh — idempotent, --dry-run (Phase 7)
  capture_snapshot.py cron-able same-day snapshot repair, --dry-run (Phase 7)
  backup_db.py       SQLite .backup() with retention, --dry-run (Phase 7)
app.py               Streamlit UI — eight screens, described below
tests/
  test_ledger.py        13 tests — entry, links, marketdata (network stubbed)
  test_performance.py   22 tests — returns.py, counterfactual.py, hand-computable synthetic prices
  test_statistics.py    25 tests — ols.py, hypotheses.py, cross-checked against scipy/statsmodels
  test_factors.py        8 tests — parser + loadings, betas recovered to machine precision
  test_screener.py      10 tests — refusal rules + prediction SE cross-checked vs statsmodels
  test_options_math.py  19 tests — vs Hull's textbook values, finite differences, py_vollib
  test_options_data.py  20 tests — RV/term-structure/quote-filtering + the paper journal
.github/workflows/
  tests.yml          CI: pytest on push/PR (synthetic data only — refresh scripts stay in cron)
docs/
  PHASES.md          build history — what each phase shipped and taught
data/                gitignored — tracker.db lives here (backups under data/backups)
requirements.txt     ONE file for everything (the per-phase files were merged)
```

Full suite: **117 tests** (`pytest tests/ -v`).

## Screen-by-screen map of `app.py`

| Screen | Reads | Purpose |
|---|---|---|
| Review queue | `links.py` | Confirm/correct inferred and unknown proceeds links. Gates everything downstream — the rotation scorecard only reads `confidence='CONFIRMED'` links. |
| New decision | `entry.py`, `marketdata.py` | Entry form (conviction/thesis/horizon), live snapshot capture, hypothetical-trade support. |
| Portfolio | `lotmatch.py`, `marketdata.py` | Open positions, live unrealized P&L, realized-P&L on known-basis closures. |
| Performance | `returns.py`, `counterfactual.portfolio_series` | Growth-of-$1 TWR curve vs SPY, TWR/annualized/max-drawdown/Sharpe±SE, XIRR expander, full-history price refresh. |
| Scorecards | `counterfactual.py` | Tabbed: Buys (alpha) / Sells (3-way grade) / Rotations (CONFIRMED-only) / Conviction. |
| Regression | `hypotheses.py`, `ols.py` | Tabbed: Dataset (with exclusion counts) / Conviction ± CI / Regression (guardrailed OLS + walk-forward) / Hypothesis (Welch's t-test on a belief). |
| Screener | `screener.py`, `factors.py`, `marketdata.py` | Tabbed: Candidate screener (live context → historical profile alpha, two intervals + comparables; never a recommendation) / Factor loadings (per-closure Fama-French betas + annualized selection alpha, with factor-data refresh). |
| Options | `options_math.py`, `optionsdata.py`, `options_journal.py` | Tabbed: Vol screener (IV30/RV30, term-structure chart + inversion, expected move vs the ticker's own earnings history — pattern described, never recommended) / Greeks lab (interactive BS pricing + educational IV solver) / New paper trade (leg-geometry-validated entry with IV/RV snapshot) / Paper journal (graded on P&L AND IV crush). |

## Design principles to preserve in new code

1. **Refusal beats a wrong answer, everywhere.** Sharpe returns `None`
   below n=20; annualization refuses under 30-day windows; XIRR returns
   `None` when undefined rather than 0; price lookups only look
   backward in time; OLS refuses collinear designs (naming the column)
   and refuses fits below 10 residual degrees of freedom; Welch's test
   refuses under 3 observations per group; confidence intervals refuse
   under n=3. **New metrics should refuse rather than degrade
   silently — match this pattern, don't add a metric that just returns
   a number no matter what.**
2. **Exclusions are counted, never silent.** Any function that drops
   rows (missing price, unknown basis, forced sell, missing snapshot
   feature) returns/logs the count and reason. `build_dataset()` in
   `hypotheses.py` is the canonical example.
3. **Forced sells are graded on timing only.** `is_discretionary=0`
   rows never get judged on the choice to sell — needing cash isn't an
   investment opinion. This propagates into Phase 4: forced sells are
   excluded from the regression dataset entirely (the exit date, and
   therefore the alpha window, wasn't a choice).
4. **A regression/screener feature must be knowable at entry.** See
   `stocktool.hypotheses.FEATURES` — each entry is tagged
   `at_entry: True/False`. `days_held` is the one deliberate exception
   (useful for self-diagnosis) and is flagged ⚠ in the UI. **Any new
   feature added to that catalog needs the same tag and the same
   flagging if it's hindsight-only.** As of Phase 5 this is two-tier:
   the Regression screen warns on hindsight features; `screener.profile()`
   **raises** on them (the screener runs before the trade, so there the
   flag is a wall, not a warning).
5. **Snapshot capture starts at first use, not retroactively.**
   VIX/momentum/52-week-high at decision time can't be backfilled.
   Rows before Phase 2 (when capture started) legitimately have NULL
   snapshot features — that's expected, not a bug.
6. **Confidence intervals are the primary output, not the point
   estimate.** Every place a coefficient or a mean-difference is shown,
   the CI (or an explicit "not enough data for one") ships with it.
7. **Walk-forward validation splits by time, never randomly.** A random
   train/test split leaks the future into the past and flatters every
   model — this is a correctness rule, not a style preference.
8. **Every computed metric gets an expandable "how this works" panel**
   in the UI: formula, intuition, failure mode. This is part of the
   learning-project goal — don't skip it for a metric added later.

## Known approximations (flagged in-UI, revisit only if they start to matter)

- The rotation scorecard grades each sell once, dollar-weighted across its
  destinations. Splits without amounts (or whose amounts don't add up to
  the sale) are refused and counted. `amount_estimated=1` marks amounts
  apportioned by buy cost rather than known; the UI shows "Est. split".
- Rotation-scorecard CASH destinations are treated as earning 0%
  (ignores interest).
- Your side of buy/sell alpha ignores your own dividends (not tracked
  in the ledger yet); SPY's side includes dividends via `adj_close` —
  mildly harsh to your numbers, never inflates them.
- Price lookups fall back to the nearest *prior* trading day within a
  5-day tolerance; beyond that the row is excluded and counted.
- Phase 4 regression/hypothesis features draw only from `snapshots`,
  which is empty before Phase 2 — early trades will drop out of any
  model that uses VIX/momentum/52-week-high.
- Fama-French factor data publishes with a lag of weeks — recently
  closed trades are excluded from loadings (and counted) until the
  library catches up. Factor loadings need ≥30 overlapping trading days
  of price AND factor coverage; shorter windows are refused, not
  estimated.
- The screener's single-trade interval mixes an HC1-robust coefficient
  covariance with the classical residual variance — the standard
  pragmatic choice, noted in `screener.py`'s docstring.
- Post-earnings moves bracket the earnings date (last close before →
  first close after): BMO/AMC timing isn't reliably known, so the window
  always contains the reaction but adds one ordinary day's drift.
- `options_math.py` prices European options; US equity options are
  American. Small gap for the near-ATM short-dated setups the module
  targets; would matter for deep-ITM puts or pre-dividend calls.
- Option-chain IV comes from Yahoo's server-side solve, quality-filtered
  (no-bid never-traded strikes excluded and counted). After hours a
  chain can legitimately have zero usable quotes.

## Outstanding data-quality homework

- **Status of the proceeds-link review queue (how many rows remain) is
  not tracked in this file — check the sidebar counter or
  `stocktool.links.queue_stats()` at the start of a session** before
  trusting the rotation scorecard or the Phase 4 dataset's discretionary
  counts.
- 24 orphan sells (pre-dating the original spreadsheet) sit on baseline
  lots with unknown cost basis, excluded from all return math and from
  the Phase 4 dataset by design. Upgrading them needs real cost bases
  from broker statements — data entry, not code work — if ever pursued.

## Running things

```bash
pip install -r requirements.txt   # one file, covers phases 1-7 + tests
pytest tests/ -v                  # expect 117 passed
streamlit run app.py

# automation (all take --dry-run; see README "Running the automation")
python scripts/refresh_prices.py    # daily closes: ledger tickers + SPY + ^VIX
python scripts/capture_snapshot.py  # repair TODAY's missing snapshots only
python scripts/backup_db.py         # .backup() API copy, keeps newest 10
```

`STOCKTOOL_DATA` overrides the data directory (default `./data`);
`STOCKTOOL_BACKUPS` overrides the backup directory (default
`<data>/backups`). Both resolve in `stocktool/config.py` and nowhere else.

## Phase status

| Phase | Topic | Status |
|---|---|---|
| 1 | Data & SQL — schema, FIFO lot matching | ✅ Done |
| 2 | Market data & decision entry — Streamlit UI, snapshots | ✅ Done |
| 3 | Performance & counterfactual grading — TWR/XIRR/Sharpe, alpha, rotation scorecard | ✅ Done |
| 4 | Statistics & regression — hand-rolled OLS, Welch's t-test, walk-forward, Regression screen | ✅ Done |
| 5 | Factor models & screening — Fama-French loadings per closure, at-entry-only candidate screener | ✅ Done |
| 6 | Options module — Black-Scholes, Greeks, IV vs RV, term structure, paper journal (analyzer only) | ✅ Done |
| 7 | Automation & polish — cron scripts, backups, CI, error-handling audit | ✅ Done |

### Post-phase notes for future sessions

- **Bootstrap clicks on a fresh clone**: prices (Portfolio/Performance ↻),
  Fama-French factors (Screener → Factor loadings ↻), and now option
  chains + earnings (Options → Vol screener ↻ — also fetches the
  ticker's price history so RV30 works).
- The Options paper journal snapshots IV/RV from **cache** at open/close;
  fetch the chain first or the snapshot records honest NULLs (the UI
  warns).
- The Phase 7 stretch item — evaluating whether the app has outgrown
  Streamlit (FastAPI/React sketch) — was deliberately **not** done: it
  was ask-first in the handoff and nothing forced it. Raise explicitly
  if wanted.

## A note on working style in this repo

Past sessions on this project (via claude.ai, not Claude Code) built
each phase by: explaining the design/tradeoffs in prose first, writing
the module with heavy teaching comments, writing tests against
hand-computable synthetic data (and cross-checking against a reference
library where one exists, e.g. Phase 4's OLS vs statsmodels), then a
headless smoke test of the affected Streamlit screens before treating
anything as done. Continuing that pattern — tests before "done," and a
sentence of *why* above any nontrivial formula — keeps this repo
consistent with itself.
