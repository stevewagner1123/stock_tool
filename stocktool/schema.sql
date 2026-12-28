-- ============================================================================
-- STOCK DECISION TRACKER — Phase 1 Schema
-- ============================================================================
-- LEARNING NOTES are embedded as comments. Read top to bottom once; each
-- table explains WHY it exists, not just what's in it.
--
-- Core design idea: a DECISION is not a POSITION.
--   * decisions  = what you chose to do, and what you believed at the time
--   * lots       = the accounting reality those decisions created
--   * closures   = how sells consumed buys (FIFO matching lives here)
--   * proceeds_links = what the money DID NEXT (your "no decision in a
--                      vacuum" requirement)
--
-- SQLite specifics worth knowing:
--   * Types are advisory ("type affinity"), not enforced like Postgres.
--     We add CHECK constraints where correctness matters.
--   * Dates are stored as TEXT in ISO-8601 (YYYY-MM-DD). SQLite has no
--     native DATE type; ISO text sorts correctly, which is all we need.
--   * PRAGMA foreign_keys must be turned ON per-connection (db.py does it).
-- ============================================================================

PRAGMA foreign_keys = ON;

-- ----------------------------------------------------------------------------
-- decisions: one row per decision event, exactly as you made it.
-- This is append-only history. We never "fix" a bad decision here; we grade it.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS decisions (
    id              INTEGER PRIMARY KEY,          -- SQLite rowid alias
    decided_on      TEXT NOT NULL,                -- ISO date 'YYYY-MM-DD'
    ticker          TEXT NOT NULL,
    action          TEXT NOT NULL CHECK (action IN ('BUY','SELL')),
    qty             REAL NOT NULL CHECK (qty > 0),
    price           REAL NOT NULL CHECK (price > 0),  -- execution price

    -- ---- What you believed at decision time (the regression features) ----
    conviction      INTEGER CHECK (conviction BETWEEN 1 AND 5),
    thesis          TEXT,                         -- controlled vocab (see vocab table)
    thesis_raw      TEXT,                         -- original free text from the sheet,
                                                  -- kept forever for auditability
    horizon         TEXT CHECK (horizon IN ('DAYS','MONTHS','YEARS') OR horizon IS NULL),
    note            TEXT,

    -- ---- Classification flags that keep the stats honest ----
    is_real         INTEGER NOT NULL DEFAULT 1,   -- 0 = hypothetical/paper
    is_discretionary INTEGER NOT NULL DEFAULT 1,  -- 0 = forced (needed cash, e.g.
                                                  -- your "Wedding Funds" sells).
                                                  -- Forced sells are graded on
                                                  -- TIMING only, never on the
                                                  -- choice to sell.

    -- ---- Data-quality bookkeeping (migration writes these) ----
    source          TEXT NOT NULL DEFAULT 'app',  -- 'sheet_import' | 'app'
    source_row      INTEGER,                      -- xlsx row, for tracing
    quality_flags   TEXT                          -- comma list, e.g. 'ORPHAN_SELL'
);

CREATE INDEX IF NOT EXISTS idx_decisions_ticker ON decisions(ticker);
CREATE INDEX IF NOT EXISTS idx_decisions_date   ON decisions(decided_on);

-- ----------------------------------------------------------------------------
-- lots: every BUY opens a lot. A lot is "N shares acquired at price P on date D".
--
-- WHY LOTS AND NOT JUST DECISIONS?
-- Your sheet's core accounting bug was treating each row independently.
-- You bought QS four separate times; when you sell 10 QS, WHICH shares did
-- you sell? The answer changes your realized return. Lots + a matching rule
-- (we use FIFO: First In, First Out — the IRS default) make it deterministic.
--
-- remaining_qty is the lot's mutable state: it counts down as sells consume it.
-- This is the ONE place we allow mutation, and it's always derivable by
-- replaying closures — a property called "reconstructibility" that lets us
-- verify the DB against itself.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS lots (
    id              INTEGER PRIMARY KEY,
    buy_decision_id INTEGER REFERENCES decisions(id),  -- NULL for baseline lots
    ticker          TEXT NOT NULL,
    opened_on       TEXT NOT NULL,
    qty             REAL NOT NULL CHECK (qty > 0),
    cost_basis      REAL,                         -- per-share. NULL = unknown basis
    remaining_qty   REAL NOT NULL,

    -- Sells of positions you owned BEFORE the sheet started (your CRWD, CRM,
    -- AAPL... rows) have no matching buy. We synthesize a "baseline" lot with
    -- unknown cost basis so the sell has something to consume. Realized-return
    -- math skips unknown-basis closures rather than inventing a number.
    is_baseline     INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_lots_ticker ON lots(ticker);

-- ----------------------------------------------------------------------------
-- closures: the FIFO matching result. One SELL decision may close multiple
-- lots (you sell 30, oldest lot has 20 -> two closure rows). One lot may be
-- closed by multiple sells (your GLDM: bought 8, sold 1 -> partial closure).
--
-- This is a classic many-to-many "join table" with payload columns —
-- the single most reusable pattern in relational design.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS closures (
    id               INTEGER PRIMARY KEY,
    sell_decision_id INTEGER NOT NULL REFERENCES decisions(id),
    lot_id           INTEGER NOT NULL REFERENCES lots(id),
    qty              REAL NOT NULL CHECK (qty > 0),
    sell_price       REAL NOT NULL,
    -- realized return per share is (sell_price - cost_basis) / cost_basis,
    -- computed at query time from the joined lot, never stored. Storing
    -- derivable values invites them to drift out of sync ("normalization").
    UNIQUE (sell_decision_id, lot_id)
);

-- ----------------------------------------------------------------------------
-- proceeds_links: YOUR REQUIREMENT — no sell is judged in a vacuum.
--
-- When you sell, the cash goes somewhere. The honest counterfactual for a
-- sell is not "what did the stock I sold do afterward?" but "what did the
-- stock I sold do, MINUS what the money earned where I actually put it."
--
--   Sold X, X went up 20%, but proceeds bought Y which went up 35%  -> GOOD sell
--   Sold X, X went up 20%, proceeds sat in cash earning ~5% APY     -> BAD sell
--   Sold X for a wedding                                            -> NOT GRADED
--                                                                      (forced; grade timing only)
--
-- destination_kind:
--   'DECISION' -> proceeds funded another logged buy (dest_decision_id set)
--   'CASH'     -> stayed in the brokerage; counterfactual return = T-bill/
--                 money-market rate over the window
--   'EXTERNAL' -> left investing entirely (wedding!); excluded from
--                 opportunity-cost grading
--
-- amount lets one sell fund several buys (or partially fund one).
-- confidence records HOW we know: migration can only infer same-day
-- rotations; you confirm or correct them in the Phase 2 UI.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS proceeds_links (
    id               INTEGER PRIMARY KEY,
    sell_decision_id INTEGER NOT NULL REFERENCES decisions(id),
    destination_kind TEXT NOT NULL CHECK (destination_kind IN ('DECISION','CASH','EXTERNAL')),
    dest_decision_id INTEGER REFERENCES decisions(id),
    amount           REAL,                         -- dollars routed; NULL = all
    confidence       TEXT NOT NULL DEFAULT 'CONFIRMED'
                     CHECK (confidence IN ('CONFIRMED','INFERRED','UNKNOWN')),
    amount_estimated INTEGER NOT NULL DEFAULT 0,   -- 1 = amount was apportioned
                                                   -- (e.g. by buy cost), not known
    CHECK (destination_kind != 'DECISION' OR dest_decision_id IS NOT NULL)
);

-- ----------------------------------------------------------------------------
-- prices: daily close cache. yfinance fills this on your machine; we never
-- hit the network during analysis. (adj_close = adjusted for splits/dividends
-- — the Phase 2 lesson on why there are two closing prices.)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS prices (
    ticker    TEXT NOT NULL,
    on_date   TEXT NOT NULL,
    close     REAL,
    adj_close REAL,
    PRIMARY KEY (ticker, on_date)
);

-- ----------------------------------------------------------------------------
-- snapshots: market context frozen at decision time. Starts empty for
-- historical rows (can't backfill beliefs) except what CAN be backfilled
-- from price history (momentum). Populated live from Phase 2 onward.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS snapshots (
    decision_id   INTEGER PRIMARY KEY REFERENCES decisions(id),
    spy_close     REAL,
    vix_close     REAL,
    mom_30d       REAL,   -- ticker's trailing 30-day return at decision time
    mom_90d       REAL,
    pct_off_52w_high REAL
);

-- ----------------------------------------------------------------------------
-- vocab: the controlled thesis vocabulary. A table (not a CHECK constraint)
-- so you can grow it from the UI without a schema migration.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS vocab (
    thesis      TEXT PRIMARY KEY,
    description TEXT
);

-- ----------------------------------------------------------------------------
-- ff_factors: daily Fama-French 3-factor returns (Phase 5), cached from
-- Ken French's data library the same way `prices` caches Yahoo — network
-- touches one module (factors.py), analysis reads only this table.
--
-- Stored as DECIMALS (0.0123 = 1.23%), converted on import: the source
-- file publishes percents, but every other return in this database is a
-- decimal, and a table that silently disagrees with its neighbors about
-- units is a bug factory.
--
--   mkt_rf : market return minus the risk-free rate ("the market factor")
--   smb    : Small Minus Big — small-cap return minus large-cap
--   hml    : High Minus Low — value (high book/market) minus growth
--   rf     : the daily risk-free rate itself
--
-- The library updates with a lag of weeks — recent windows legitimately
-- have no factor coverage. Loadings code must EXCLUDE AND COUNT those
-- windows (design rule: exclusions are counted, never silent).
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ff_factors (
    on_date TEXT PRIMARY KEY,   -- ISO 'YYYY-MM-DD', trading days only
    mkt_rf  REAL NOT NULL,
    smb     REAL NOT NULL,
    hml     REAL NOT NULL,
    rf      REAL NOT NULL
);

-- ============================================================================
-- PHASE 6 — OPTIONS MODULE (analyzer + paper-trading journal, nothing else)
-- ============================================================================
-- The same split as the rest of the schema, applied to options:
--   * option_paper_trades / option_legs = decisions you chose to log
--     (paper-only by construction — there is no execution path anywhere)
--   * option_chains / realized_vol_cache / earnings_dates = cached market
--     data, rebuildable by refetching; losing them costs a download, not truth
--   * option_vol_snapshots = context frozen at open/close time, which CANNOT
--     be refetched later (same "snapshots can't wait" lesson as Phase 2)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- option_chains: daily snapshot cache of a ticker's option chain.
--
-- WHY SNAPSHOT-PER-DAY AND NOT LATEST-ONLY: implied volatility is the thing
-- being studied, and it MOVES — an IV30 from yesterday answers a different
-- question than one from today. Keying on (ticker, on_date, ...) keeps every
-- fetch, so "what did the term structure look like the day before earnings?"
-- stays answerable. yfinance chain fetches are slow and rate-limited; the
-- cache means analysis never refetches what a screen already pulled today.
--
-- implied_vol is Yahoo's server-side solve, stored as a DECIMAL (0.45 = 45%),
-- like every other rate in this database. It can be garbage on illiquid
-- quotes (zero bid, zero volume) — consumers must quality-filter, and
-- optionsdata.py counts what it excludes rather than averaging junk.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS option_chains (
    ticker        TEXT NOT NULL,
    on_date       TEXT NOT NULL,                 -- fetch date (snapshot day)
    expiry        TEXT NOT NULL,                 -- ISO expiry date
    strike        REAL NOT NULL CHECK (strike > 0),
    opt_type      TEXT NOT NULL CHECK (opt_type IN ('CALL','PUT')),
    bid           REAL,
    ask           REAL,
    last          REAL,
    implied_vol   REAL,                          -- decimal; NULL = not solved
    open_interest INTEGER,
    volume        INTEGER,
    spot          REAL,                          -- underlying close at fetch
    PRIMARY KEY (ticker, on_date, expiry, strike, opt_type)
);

CREATE INDEX IF NOT EXISTS idx_chains_ticker_date
    ON option_chains(ticker, on_date);

-- ----------------------------------------------------------------------------
-- realized_vol_cache: trailing realized volatility, computed from `prices`.
--
-- RV is derivable (annualized stdev of daily log returns over `window`
-- trading days), so this is a pure cache — but the computation walks a
-- window of price rows per (ticker, date, window) triple, and the options
-- screen wants several windows at once. Caching keeps page loads honest
-- about where time goes. rv is an annualized DECIMAL, same units as
-- implied_vol above so IV/RV is a straight division.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS realized_vol_cache (
    ticker  TEXT NOT NULL,
    on_date TEXT NOT NULL,                       -- window ENDS here
    window  INTEGER NOT NULL CHECK (window > 1), -- trading days (20/30/60/90)
    rv      REAL NOT NULL,
    PRIMARY KEY (ticker, on_date, window)
);

-- ----------------------------------------------------------------------------
-- earnings_dates: cached earnings calendar per ticker (past and upcoming).
--
-- Needed twice: "days to next earnings" on the vol screener, and the
-- historical post-earnings move distribution (which reads `prices` around
-- each past date). Yahoo's calendar is best-effort data — dates get
-- rescheduled — so fetched_on records staleness instead of pretending
-- the cache is truth.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS earnings_dates (
    ticker     TEXT NOT NULL,
    on_date    TEXT NOT NULL,                    -- the earnings date itself
    fetched_on TEXT NOT NULL,                    -- when we learned of it
    PRIMARY KEY (ticker, on_date)
);

-- ----------------------------------------------------------------------------
-- option_paper_trades: the options analogue of `decisions` — what you chose
-- to log, with what you believed at the time. PAPER ONLY: is_real does not
-- exist here because no options trade in this tool is ever real; there is
-- no order path, no broker, and grading code treats every row as practice.
--
-- Sign convention (the one place options P&L goes wrong):
--   open_cost   = net dollars PAID to open (a credit structure is negative)
--   close_value = net dollars RECEIVED to close (paying to close is negative)
--   realized P&L = close_value - open_cost, computed at query time like
--   closures' realized return — derivable values are never stored.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS option_paper_trades (
    id          INTEGER PRIMARY KEY,
    opened_on   TEXT NOT NULL,                   -- ISO date
    ticker      TEXT NOT NULL,
    strategy    TEXT NOT NULL CHECK (strategy IN
                    ('CALENDAR','STRADDLE','STRANGLE','VERTICAL',
                     'IRON_CONDOR','SINGLE_LEG')),
    thesis      TEXT,                            -- shares the stock vocab table
    conviction  INTEGER CHECK (conviction BETWEEN 1 AND 5),
    note        TEXT,
    open_cost   REAL NOT NULL,                   -- see sign convention above
    closed_on   TEXT,                            -- NULL = still open
    close_value REAL,
    close_note  TEXT,
    CHECK ((closed_on IS NULL) = (close_value IS NULL))  -- close is atomic
);

-- ----------------------------------------------------------------------------
-- option_legs: normalized child rows, one per leg — NOT a JSON blob.
-- A calendar spread is two rows; an iron condor is four. Normalized legs
-- mean SQL can answer "every short leg expiring this week" without parsing
-- anything — the same reason closures is a join table and not a list column.
-- entry_price is per-share premium (contracts are ×100 like everything
-- quoted); NULL means unknown, and stays unknown.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS option_legs (
    id          INTEGER PRIMARY KEY,
    trade_id    INTEGER NOT NULL REFERENCES option_paper_trades(id),
    opt_type    TEXT NOT NULL CHECK (opt_type IN ('CALL','PUT')),
    side        TEXT NOT NULL CHECK (side IN ('LONG','SHORT')),
    qty         INTEGER NOT NULL CHECK (qty > 0),
    strike      REAL NOT NULL CHECK (strike > 0),
    expiry      TEXT NOT NULL,
    entry_price REAL                             -- per share; NULL = unknown
);

CREATE INDEX IF NOT EXISTS idx_legs_trade ON option_legs(trade_id);

-- ----------------------------------------------------------------------------
-- option_vol_snapshots: IV/RV context frozen when a paper trade opens and
-- closes. This is the mechanism actually being bet on in a volatility
-- trade — a short-vol calendar wins or loses on the IV crush, not on the
-- underlying's direction — so grading needs before AND after, and "after"
-- can't be refetched once the moment passes (Phase 2's snapshot lesson,
-- twice per trade).
--   term_slope = near-term ATM IV minus far-term ATM IV; positive means the
--   term structure is INVERTED (near premium rich, the earnings signature).
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS option_vol_snapshots (
    trade_id         INTEGER NOT NULL REFERENCES option_paper_trades(id),
    taken_at         TEXT NOT NULL CHECK (taken_at IN ('OPEN','CLOSE')),
    on_date          TEXT NOT NULL,
    spot             REAL,
    iv30             REAL,                       -- NULLs = fetch failed;
    rv30             REAL,                       -- recorded 'we tried', same
    term_slope       REAL,                       -- as the snapshots table
    days_to_earnings INTEGER,
    PRIMARY KEY (trade_id, taken_at)
);
