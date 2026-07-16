# Build history

This project is built in phases, each one a chapter of the curriculum:
learn the domain (SQL, market-data quirks, return math, statistics) by
building it partly by hand before trusting a library. This file condenses
the per-phase explainers (formerly `PHASE2.md` / `PHASE3.md` / `PHASE4.md`)
into one document: **what each phase shipped, and what it taught.**

Install/run instructions live in `README.md` — there is now a single
`requirements.txt` covering everything below.

---

## Phase 1 — Data & SQL (schema + FIFO lot matching)

The foundation: an append-only `decisions` log as the single source of
truth, with everything else (`lots`, `closures`, `proceeds_links`,
`snapshots`) derived and rebuildable by replaying it.

| File | What it is |
|---|---|
| `stocktool/schema.sql` | The data model. The comments ARE the documentation — start here. |
| `stocktool/db.py` | sqlite3 connection + init helpers. No ORM, on purpose: the point was learning SQL. |
| `stocktool/lotmatch.py` | FIFO lot-matching engine. Rerunnable — wipes and rebuilds derived tables from the log. |
| `stocktool/config.py` | Data-path resolution (`STOCKTOOL_DATA`, falling back to `./data`). The ONLY place a data path is constructed. |
| `scripts/migrate_sheet.py` | One-time xlsx import (already run; kept for provenance). |
| `scripts/seed_demo.py` | Fictional demo ledger for public-repo users. |
| `scripts/verify.py` | Reconciliation & realized-P&L report. |

**Lessons encoded:** append-only logs beat mutable state (derived tables
are disposable, the ledger never is); FIFO matching is a replay problem,
not a bookkeeping problem; unknown cost basis stays unknown — the 24
orphan sells that predate the spreadsheet sit on unknown-basis baseline
lots and are excluded from all return math rather than guessed at.

---

## Phase 2 — Streamlit UI (review queue · decision entry · portfolio)

Drop-in addition — no schema changes.

| File | What it is |
|---|---|
| `app.py` | The Streamlit skin. Read the top docstring first — it explains the rerun model, the one concept that makes Streamlit make sense. |
| `stocktool/links.py` | Proceeds-link review engine (pure logic). |
| `stocktool/marketdata.py` | yfinance price cache + decision-time snapshot capture. The close vs adj_close lesson lives here. |
| `stocktool/entry.py` | Append-only decision recorder. Enforces: every decision attempts a snapshot; every sell enters the review queue. |
| `tests/test_ledger.py` | The first pytest suite — 10 tests, all against in-memory DBs, zero network. |

**Deliberately NOT built in this phase:**
- **Equity curve vs SPY** — needs time-weighted returns to handle cash
  flows honestly; a naive version would mislead. That became Phase 3's
  opening lesson, not a UI afterthought.
- **Editing decisions** — the table is append-only by design. If typo
  correction becomes a real need, it gets designed as a flagged
  amendment, not an UPDATE.
- **Rotation scorecard** — locked behind an empty review queue on purpose.

**Lessons encoded:**
- **Streamlit's rerun model** (top of `app.py`): the whole script reruns
  on every interaction; `st.form` batches input; `st.session_state`
  persists. This is why logic lives in `stocktool/` — code in `app.py`
  executes dozens of times per session.
- **close vs adj_close** (`marketdata.py`): returns use adjusted, fills
  compare against raw; adjusted history is a moving target, hence the
  upsert.
- **pytest** (`tests/test_ledger.py`): fixtures give each test a fresh
  in-memory DB; `monkeypatch` stubs the network so tests are fast and
  deterministic. `assert` is the whole API.
- **Snapshot capture starts at first use, not retroactively** — VIX,
  momentum, and 52-week-high at decision time can never be backfilled,
  so rows before this phase legitimately have NULL snapshot features.

---

## Phase 3 — Performance & counterfactual grading

Drop-in on top of Phase 2. No schema changes.

| File | What it is |
|---|---|
| `stocktool/returns.py` | Return math from first principles: simple vs log, TWR (with the flow-timing convention lesson), XIRR by bisection, drawdown, Sharpe **with standard error**, Sortino. Pure functions, zero I/O. |
| `stocktool/counterfactual.py` | The grading engine: per-closure alpha vs SPY over identical windows, three-way sell grading, the rotation scorecard (CONFIRMED links only), conviction calibration, and the daily portfolio series for the TWR curve. Cache-only — never touches the network. |
| `app.py` (updated) | Two new screens: **Performance** (growth-of-$1 vs SPY, TWR/XIRR/drawdown/Sharpe±SE, full-history refresh) and **Scorecards** (Buys · Sells · Rotations · Conviction tabs). |
| `tests/test_performance.py` | 16 tests against hand-computable synthetic prices. |

**Lessons encoded:**
- **TWR vs XIRR**: TWR = how good were the picks (fair vs SPY);
  XIRR = what your actual dollars earned given timing. Their gap is a
  diagnosis.
- **The flow-timing convention bug** (caught by this phase's own tests):
  deposit-style flows belong at start of day; trade-style flows at end —
  the wrong choice silently deletes rotation-day gains.
  `test_flow_convention_matters` preserves the bug as a lesson.
- **Alpha over identical windows** is the only fair buy grade; raw
  returns grade the market, not you.
- **Sells get three grades, never one** — and forced sells get timing only.
- **Refusal as a feature**: stale prices return None; Sharpe declines
  below n=20; annualization declines under 30 days; the equity curve
  hides itself when tickers lack coverage. Every metric would rather be
  absent than wrong.

**Known approximations (flagged in-UI, fix if they start to matter):**
- CASH rotation destinations earn 0% (ignores interest).
- Your side of alpha ignores your own dividends (the ledger doesn't
  track them yet); SPY's side includes them via adj_close — slightly
  harsh on you, never flattering.

---

## Phase 4 — Statistics & regression (beliefs meet confidence intervals)

Additive on top of Phase 3. No schema changes. One dependency added:
`statsmodels` — used ONLY by the tests, as the reference implementation
the hand-rolled OLS must match. The app itself runs on pure Python math.

| File | What it is |
|---|---|
| `stocktool/ols.py` | The textbook module: OLS via the normal equations with hand-written Gauss–Jordan elimination, classical AND HC1-robust standard errors, and the Student-t distribution built from scratch (Lanczos log-gamma + incomplete-beta continued fraction). Also Welch's t-test and t-based mean CIs. Pure functions, zero I/O. |
| `stocktool/hypotheses.py` | The bridge: `build_dataset()` (one row per known-basis discretionary closure, exclusions counted by reason), `run_regression()` (guardrailed fit + walk-forward validation), `test_hypothesis()` (belief → Welch test → honest verdict), `conviction_calibration_ci()` (the Phase 3 chart, now with real intervals). |
| `tests/test_statistics.py` | 25 tests. The hand-rolled t-CDF matches scipy to 1e-10; betas/SEs/robust-SEs match statsmodels to machine precision; the dataset builder is proven on a hand-checkable synthetic ledger (+20% vs SPY +5% → alpha +15pp). |

> **Provenance note:** this phase's screen was originally wired into
> `app.py` by a one-time patch script (`scripts/apply_phase4.py`) built in
> a session that didn't have the live `app.py` — it verified three anchor
> points, edited only those, and appended the screen. It was applied on
> 2026-07-15 and then retired: unlike `migrate_sheet.py` (which documents
> how personal data entered the ledger), a fully-applied code patch has no
> provenance value beyond this paragraph — the screen itself lives in
> `app.py`, section "SCREEN 6".

**The screen: Regression (four tabs):**
- **Dataset** — the observations, plus everything excluded and why
  (unknown basis, forced sells, hypotheticals, missing SPY coverage).
- **Conviction ± CI** — the Phase 3 calibration chart with 95%
  t-intervals; buckets under n=3 get no error bar at all rather than a
  fake one.
- **Regression** — pick up to 4 features (conviction, VIX-at-entry,
  30/90-day momentum, % off 52-week high, position size, and days-held —
  flagged ⚠ hindsight). Output leads with the confidence interval, not
  the coefficient, plus a walk-forward check: fit on the earliest 70% of
  buys, predict the rest, and say plainly whether the model beats "just
  predict the average."
- **Hypothesis** — state a belief as a filter ("conviction ≥ 4 AND
  thesis = China") and get one of three honest verdicts: *not testable*
  (under 3 trades per side), *consistent with luck* (interval spans
  zero), or *supported* — always with its interval and sample sizes
  attached.

**Lessons encoded:**
- **OLS is just the normal equations** — (X'X)b = X'y — and everything
  after that is about how much to trust b.
- **The standard error is the real answer** at n≈30: a coefficient is
  one draw from a cloud; the CI is the cloud's width.
- **Robust (HC1) errors by default**: a 2-day trade and a 2-year trade
  are not equally noisy, and classical errors pretend they are.
- **The t-distribution isn't magic**: its CDF is the regularized
  incomplete beta, computable with a 40-line continued fraction — built
  here so no p-value comes from a black box.
- **Walk-forward splits by time, never randomly** — random splits leak
  the future into the past and flatter every model.
- **Refusal as a feature, continued**: max 4 features; ≥10 residual
  degrees of freedom or no fit; collinear columns rejected *by name*;
  Welch refuses under 3 per side; CIs refuse under n=3; walk-forward
  skips itself when the test set would be noise grading noise.
- **A feature must have been knowable at entry** to belong in a
  screener; `days_held` is allowed for self-diagnosis but permanently
  flagged.

**Honest caveats baked into the verdict text:**
- Hypotheses chosen *after* seeing some of the trades inflate apparent
  significance — "supported" always reads "pattern worth watching, not a
  law."
- "Does not beat the baseline" out of sample is a common, correct result
  at this sample size. It's the guardrail working, not the tool failing.

---

## Phase 5 — Factor models & screening (was the win skill, or a costume?)

Additive on top of Phase 4. One schema addition (`ff_factors`, a cache
table — derived data, not truth), zero new dependencies: the factor file
is fetched and parsed with the standard library, and the factor
regressions run on Phase 4's own hand-rolled `ols.fit`. New phase, old
parts — by design.

| File | What it is |
|---|---|
| `stocktool/factors.py` | Fama-French 3-factor machinery: a by-hand parser for Ken French's crusty academic CSV (percent→decimal at the door, missing-markers skipped), a cache-refresh mirroring `marketdata.py`'s network discipline, and per-closure factor regressions — daily excess returns on Mkt-RF/SMB/HML via `ols.fit`. |
| `stocktool/screener.py` | The candidate screener: ticker + planned conviction + live context → "decisions with this profile historically ran +X% vs SPY (n=…, interval …)". Two views: the regression prediction (with TWO intervals — mean-of-profile and single-trade) and the k nearest comparable past trades (z-scored distance, no linearity assumed). |
| `app.py` (updated) | Seventh screen: **Screener** (Candidate screener · Factor loadings tabs), with factor-data refresh and "how this works" panels throughout. |
| `tests/test_factors.py` | 8 tests — parser proven on a crafted sample (missing markers, annual rows, prose all handled); loadings recover known betas to machine precision on noiseless synthetic series; every refusal path counted. |
| `tests/test_screener.py` | 10 tests — the hard rule and no-imputation refusals; hand-checkable point predictions; prediction SE cross-checked against statsmodels' HC1 covariance; comparables ranking and its n<3 CI refusal. |

**The lessons this phase encoded:**
- **Alpha vs SPY has two causes and can't tell them apart**: a rented
  style tilt that happened to run, or genuine selection. The 3-factor
  regression separates them — the betas are the rent, the intercept is
  the only part plausibly *you*.
- **A start-to-end return is one observation** — exposures only reveal
  themselves in day-to-day covariance, which is why loadings need a
  daily series (≥30 overlapping days, refused below that) while Phase 3
  alphas needed only two prices.
- **Date alignment is where factor code lies by accident**: weekend
  returns align with factor rows for free *only* when the price cache
  has every trading day; pairs spanning cache gaps are dropped AND
  counted, never silently misaligned.
- **The hindsight flag became a wall**: Phase 4 let `days_held` into
  regressions with a ⚠ label; `screener.profile()` raises on it. Same
  catalog (`hypotheses.FEATURES`), stricter contract — because a
  screener runs *before* the trade.
- **Two intervals, two questions**: x'Cov(b)x is the uncertainty of the
  *average* trade with this profile; adding the residual variance gives
  the (much wider) interval a *single* trade lives in. Staring at the
  narrow one while making one trade is the classic misread.
- **No imputation, by name**: a candidate missing a requested feature is
  refused with the feature named — a screener that silently fills in a
  momentum value is fabricating market data.
- **The comparables view is the non-parametric second opinion**: nearest
  past trades in z-scored feature space assume nothing about linearity.
  When it disagrees with the regression, believe neither and read the rows.

**Honest caveats:**
- The factor library publishes with a lag of weeks — recently closed
  trades have no coverage and are excluded (and counted) until it
  catches up.
- Factor betas on a single trade's window are noisy; the CI on the
  annualized alpha is the output, and exposures whose CI spans zero are
  marked as indistinguishable from none.
- The screener describes ~40 of one person's past trades. It is a
  mirror, not a market model, and its output is never a recommendation.

---

## Phase 6 — Options module (analyzer + paper journal, never an executor)

Additive on top of Phase 5. Five schema additions (all either caches or
the options analogue of the decision ledger), one dependency added:
`py_vollib` — used ONLY by the tests, as the independent reference the
hand-rolled Black-Scholes must match (the statsmodels pattern, again).

The charter, fixed before any code: this module lets you **reproduce the
volatility signals yourself** (IV30/RV30, term-structure inversion,
expected move) instead of taking a YouTube trader's claims on faith, and
grade hypothetical trades honestly. No brokerage integration, no order
paths, no recommendations — requests to add them get refused, not
deferred.

| File | What it is |
|---|---|
| `stocktool/options_math.py` | The textbook module: normal CDF built from scratch (Taylor series + the same Lentz continued fraction `ols.py` used for the incomplete beta), Black-Scholes-Merton pricing, all five Greeks in closed form, a Newton-with-bisection-fallback IV solver, and the expected-move formulas. Module docstring carries the assumptions AND how the real world breaks each one. Pure functions, zero I/O. |
| `stocktool/optionsdata.py` | The messy-feed module: option-chain snapshot cache (keyed per fetch day — IV history stays answerable), hand-computed realized vol with an RV cache, quote-quality filtering (junk IVs excluded and counted, never averaged), ATM term structure with total-variance interpolation for IV30, earnings-date cache, and the historical post-earnings move distribution. Network touches only the two `refresh_*` functions. |
| `stocktool/options_journal.py` | The paper journal: leg-geometry validation (a "straddle" of two calls is rejected by name), open/close each freeze an IV/RV snapshot, and grading returns **two grades** — P&L and IV crush — because a vol trade contains two separable claims. |
| `stocktool/schema.sql` (extended) | `option_chains`, `realized_vol_cache`, `earnings_dates` (caches), `option_paper_trades` + `option_legs` (the ledger analogue, normalized rows not blobs), `option_vol_snapshots` (context frozen at open AND close). |
| `app.py` (updated) | Eighth screen: **Options** — Vol screener (IV30/RV30, term-structure chart, expected move vs the ticker's own earnings history, the short-vol pattern *described, never recommended*) · Greeks lab (interactive pricing + the educational IV solver) · New paper trade · Paper journal. |
| `tests/test_options_math.py` | 19 tests: CDF pinned to `math.erf` at ~1e-15 including the series/continued-fraction seam; Hull's textbook values; put-call parity as an identity; every Greek confirmed against finite differences; IV round-trips; the whole surface cross-checked against py_vollib. |
| `tests/test_options_data.py` | 20 tests: RV on envelope-computable synthetic returns; quality-filter exclusions counted; total-variance interpolation hand-checked; earnings-move bracketing and its exclusions; journal geometry refusals, P&L sign convention, and the crush grade end to end — all in-memory, zero network. |

**Lessons encoded:**
- **Black-Scholes is the market's shared language, not a true model** —
  every assumption is violated in a *visible* way (fat tails → skew,
  non-constant vol → term structure), and you can't read the deviations
  without the baseline.
- **IV is a price, RV is history**; their ratio is the variance risk
  premium made visible, and the rare violent exceptions are why selling
  it is not free money.
- **Term-structure inversion is the earnings signature**: the front
  expiry must cram the event into days; the collapse afterward (IV
  crush) is the actual mechanism a short-vol trade bets on — so the
  journal grades the crush separately from P&L.
- **Interpolate IV in total variance** (σ²t), the axis where a straight
  line is defensible; never extrapolate outside quoted expiries.
- **A quote must earn its way into an average** — zero-bid, never-traded
  strikes carry fabricated IVs; they are excluded and counted.
- **Conditioning matters**: deep-ITM options carry almost no vol
  information, so even a perfect solver can't recover their IV past
  ~1e-6 — the test suite documents the floor instead of hiding it.
- **Numerics rhyme**: the normal CDF's continued fraction is the same
  Lentz machinery as Phase 4's incomplete beta; Newton-with-a-bracket is
  XIRR's never-diverge philosophy with a faster engine.

**Honest caveats (flagged in-UI):**
- Post-earnings moves bracket the date (last close before → first close
  after) because BMO/AMC timing isn't reliably known — the window always
  contains the reaction but adds one day's drift.
- The formulas price European options; US equity options are American.
  Near-ATM and short-dated (this module's use case) the gap is small.
- Yahoo chains after hours often quote zero bids everywhere — the
  screener will honestly report "no usable quotes" rather than compute
  from junk.

---

## Phase 7 — Automation & polish

The phase where the tool starts maintaining itself. No schema changes,
no new dependencies.

| File | What it is |
|---|---|
| `scripts/refresh_prices.py` | Cron-able daily close refresh for every ledger ticker + SPY + ^VIX. Idempotent (upserts), rate-limit polite (`--sleep`), per-ticker failure isolation, `--dry-run`, exit code says whether anything failed. |
| `scripts/capture_snapshot.py` | The snapshot safety net: repairs TODAY's missing/all-NULL decision snapshots, and refuses to touch any other day — a backfilled VIX is a different day's fear (the Phase 2 lesson enforced in automation). |
| `scripts/backup_db.py` | Timestamped backups via SQLite's `.backup()` API (read-consistent against concurrent writes — a plain file copy is not), retention of the newest N, `--dry-run`, destination via `$STOCKTOOL_BACKUPS` (config.py stays the only path authority). |
| `.github/workflows/tests.yml` | CI runs the pytest suite on push/PR — safe because tests are 100% synthetic. The refresh scripts are deliberately NOT in CI: a cloud runner has no `data/` to refresh; local-first automation lives in cron. |
| `README.md` (updated) | "Running the automation" section: crontab example, restore procedure, the Actions caveat. |

**Lessons encoded:**
- **Automation only touches derived state.** `prices`, `snapshots`,
  backup files — never `decisions`. The append-only table has no
  automated writers, by charter.
- **A backup that might be silently corrupt is worse than no backup**,
  because it retires your caution — hence the `.backup()` API and an
  integrity-checked restore path.
- **`--dry-run` before crontab**: the 2am failure you debug at 9am was
  almost always visible in a dry run you didn't do.
- **Error-handling audit** (the polish half): every yfinance touchpoint
  degrades to a report dict; every division in the engines is guarded by
  construction (CHECK constraints, refusals) or by explicit `None`
  handling; the learn-panel pattern was checked for drift across screens
  (none found — one `learn()` helper now codifies it).

**Deliberately not done:** the optional "has the app outgrown Streamlit?"
evaluation (a FastAPI/React migration sketch) — flagged as ask-first in
the handoff, and nothing in Phases 6–7 hit a Streamlit wall that would
justify it. Raise it again if the options screener's interactivity starts
to chafe.
