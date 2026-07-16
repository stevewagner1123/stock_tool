"""Options market data: chain snapshots, realized vol, term structure.

This is marketdata.py's discipline applied to a messier feed: the network
touches ONLY the two refresh_* functions, everything else reads cache
tables, and a failed fetch degrades to "cache is stale" instead of "screen
is broken."

LESSON 1 — IMPLIED vs REALIZED VOLATILITY (the module's central pair)
---------------------------------------------------------------------
REALIZED vol (RV) is history: the annualized standard deviation of daily
log returns the stock actually printed. Computed here by hand from the
`prices` cache — no library call, so every step is inspectable:

    rv = stdev(daily log returns over N trading days) * sqrt(252)

IMPLIED vol (IV) is a price: the sigma that makes Black-Scholes reproduce
an option's market quote. It is the market's bid on FUTURE realized vol
over that option's life, plus a risk premium. The screener's core ratio,
IV30/RV30, asks: "is the market charging more for the next 30 days than
the last 30 days delivered?" Persistently yes — the VARIANCE RISK
PREMIUM — is the documented edge behind selling vol around events; the
rare violent exceptions are why that edge is not free money.

LESSON 2 — WHY QUOTES MUST BE QUALITY-FILTERED, NOT AVERAGED
------------------------------------------------------------
Yahoo's chain includes strikes nobody trades: zero bid, zero volume, and
an "implied vol" solved from a stale last-print. Averaging those into an
ATM IV fabricates a number (design rule: no fabricated numbers, anywhere).
Every consumer below filters quotes through _quote_ok() and COUNTS what
it excluded, so a thin chain shows up as "3 usable quotes, 41 excluded"
instead of a confident wrong IV.

LESSON 3 — TERM STRUCTURE, AND WHY INVERSION IS THE EARNINGS SIGNATURE
----------------------------------------------------------------------
Plot ATM IV against expiry. Normally it slopes gently UP (more time = more
uncertainty = more premium per unit time... roughly). Before a known event
the front expiries must price the event's entire move into a few days, so
near-term IV spikes ABOVE far-term: an INVERTED structure. After the
event the front collapses ("IV crush") — that collapse, not the stock's
direction, is what a short-vol earnings trade is actually betting on.

Interpolation note: IV30 is interpolated between the two bracketing
expiries in TOTAL VARIANCE (sigma^2 * t), not in sigma — variance is the
thing that adds across time, so it's the axis where a straight line is
defensible. No bracketing expiries -> None, never an extrapolation.
"""

from __future__ import annotations
import math
import sqlite3
from datetime import date, timedelta

TRADING_DAYS = 252     # annualization convention, same as factors.py

# Quote-quality thresholds (LESSON 2). An IV outside these bounds came
# from a degenerate solve, not a market.
IV_MIN, IV_MAX = 0.01, 5.0

# A before/after pair straddling an earnings date more than this many
# calendar days apart spans a price-cache gap, not an earnings reaction.
EARNINGS_MAX_SPAN = 7


def _yf():
    """Lazy import, same trick as marketdata._yf(): pure-logic tests never
    touch the network stack, and the app opens even if yfinance breaks."""
    import yfinance
    return yfinance


# ---------------------------------------------------------------------------
# Chain snapshot cache (network code, part 1 of 2)
# ---------------------------------------------------------------------------

def refresh_chain(con: sqlite3.Connection, ticker: str,
                  max_expiries: int = 12) -> dict:
    """Pull today's option chain snapshot for `ticker` into option_chains.

    One network call per expiry — that's Yahoo's API shape — so
    max_expiries caps the damage on names with weekly strikes years out.
    12 expiries comfortably covers a term-structure read. Upsert on the
    natural key: refetching the same day overwrites with fresher quotes.
    Returns a report dict; never raises on network failure.
    """
    ticker = ticker.strip().upper()
    today = date.today().isoformat()
    report = {"ticker": ticker, "on_date": today, "expiries": 0, "rows": 0,
              "failed_expiries": [], "spot": None, "error": None}
    try:
        yf = _yf()
        tk = yf.Ticker(ticker)
        h = tk.history(period="5d", auto_adjust=False)
        if h.empty:
            report["error"] = f"no price history for {ticker} — bad symbol?"
            return report
        spot = float(h["Close"].iloc[-1])
        report["spot"] = spot
        expiries = list(tk.options or [])[:max_expiries]
        if not expiries:
            report["error"] = f"{ticker} has no listed options"
            return report
    except Exception as e:
        report["error"] = f"fetch failed: {e}"
        return report

    for expiry in expiries:
        # The try covers parsing too, not just the fetch: if Yahoo renames
        # a column tomorrow, that's a failed expiry to report, not a
        # crashed screen (best-effort contract).
        try:
            chain = tk.option_chain(expiry)
            for opt_type, df in (("CALL", chain.calls), ("PUT", chain.puts)):
                for _, row in df.iterrows():
                    con.execute(
                        """INSERT OR REPLACE INTO option_chains
                           (ticker, on_date, expiry, strike, opt_type, bid,
                            ask, last, implied_vol, open_interest, volume,
                            spot)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (ticker, today, expiry, float(row["strike"]),
                         opt_type,
                         _f(row.get("bid")), _f(row.get("ask")),
                         _f(row.get("lastPrice")),
                         _f(row.get("impliedVolatility")),
                         _i(row.get("openInterest")), _i(row.get("volume")),
                         spot))
                    report["rows"] += 1
        except Exception:
            report["failed_expiries"].append(expiry)
            continue
        report["expiries"] += 1
    con.commit()
    return report


def _f(v) -> float | None:
    """Float-or-None: Yahoo hands back NaN for absent quotes, and a NaN
    stored in SQLite would poison every aggregate that touches it."""
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _i(v) -> int | None:
    try:
        f = float(v)
        return int(f) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def latest_chain_date(con: sqlite3.Connection, ticker: str) -> str | None:
    r = con.execute(
        "SELECT MAX(on_date) d FROM option_chains WHERE ticker=?",
        (ticker.upper(),)).fetchone()
    return r["d"]


# ---------------------------------------------------------------------------
# Earnings calendar cache (network code, part 2 of 2)
# ---------------------------------------------------------------------------

def refresh_earnings(con: sqlite3.Connection, ticker: str,
                     limit: int = 16) -> dict:
    """Cache past + upcoming earnings dates. Yahoo reschedules these, so
    rows are upserted and fetched_on records staleness. Best-effort."""
    ticker = ticker.strip().upper()
    today = date.today().isoformat()
    report = {"ticker": ticker, "rows": 0, "error": None}
    try:
        df = _yf().Ticker(ticker).get_earnings_dates(limit=limit)
        if df is None or df.empty:
            report["error"] = f"no earnings calendar for {ticker}"
            return report
        dates = sorted({idx.date().isoformat() for idx in df.index})
    except Exception as e:
        report["error"] = f"fetch failed: {e}"
        return report
    for d in dates:
        con.execute(
            """INSERT OR REPLACE INTO earnings_dates (ticker, on_date, fetched_on)
               VALUES (?,?,?)""", (ticker, d, today))
        report["rows"] += 1
    con.commit()
    return report


def next_earnings(con: sqlite3.Connection, ticker: str,
                  asof: str | None = None) -> dict | None:
    """The next cached earnings date on/after `asof`, with the day count
    the screener displays. None = nothing cached ahead (which may just
    mean the cache is stale — the UI says which)."""
    asof = asof or date.today().isoformat()
    r = con.execute(
        """SELECT on_date FROM earnings_dates
           WHERE ticker=? AND on_date>=? ORDER BY on_date LIMIT 1""",
        (ticker.upper(), asof)).fetchone()
    if not r:
        return None
    days = (date.fromisoformat(r["on_date"]) - date.fromisoformat(asof)).days
    return {"on_date": r["on_date"], "days": days}


# ---------------------------------------------------------------------------
# Realized volatility (cache-only: reads `prices`, writes the RV cache)
# ---------------------------------------------------------------------------

def realized_vol(con: sqlite3.Connection, ticker: str, window: int = 30,
                 asof: str | None = None) -> float | None:
    """Annualized realized vol over the trailing `window` trading days,
    hand-computed from cached adj_close (returns across time -> adjusted,
    the Phase 2 lesson).

        r_i = ln(P_i / P_{i-1});   rv = stdev(r, sample) * sqrt(252)

    sqrt(252) because variance — not stdev — adds across independent-ish
    days: 252 trading days of daily variance stack into annual variance,
    and the square root carries that to stdev.

    Refuses (None) when fewer than `window` returns exist in cache —
    an "RV30" built on 11 days would be a fabricated number wearing a
    label. Results are cached per (ticker, asof-date, window).
    """
    ticker = ticker.upper()
    asof = asof or date.today().isoformat()
    if window < 2:
        return None

    hit = con.execute(
        """SELECT rv FROM realized_vol_cache
           WHERE ticker=? AND on_date=? AND window=?""",
        (ticker, asof, window)).fetchone()
    if hit:
        return hit["rv"]

    px = con.execute(
        """SELECT adj_close FROM prices
           WHERE ticker=? AND on_date<=? AND adj_close IS NOT NULL
           ORDER BY on_date DESC LIMIT ?""",
        (ticker, asof, window + 1)).fetchall()
    if len(px) < window + 1:
        return None                     # not enough history — refuse
    closes = [r["adj_close"] for r in reversed(px)]   # back to chronological
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:])]
    n = len(rets)
    mean = sum(rets) / n
    var = sum((r - mean) ** 2 for r in rets) / (n - 1)
    rv = math.sqrt(var) * math.sqrt(TRADING_DAYS)

    con.execute(
        """INSERT OR REPLACE INTO realized_vol_cache
           (ticker, on_date, window, rv) VALUES (?,?,?,?)""",
        (ticker, asof, window, rv))
    con.commit()
    return rv


# ---------------------------------------------------------------------------
# ATM IV and the term structure (cache-only)
# ---------------------------------------------------------------------------

def _quote_ok(row) -> tuple[bool, str | None]:
    """LESSON 2 in code. A quote earns its way into an average by showing
    evidence of a market: a live bid, or a trade today. Returns
    (usable, exclusion_reason)."""
    iv = row["implied_vol"]
    if iv is None:
        return False, "no_iv"
    if not (IV_MIN <= iv <= IV_MAX):
        return False, "iv_out_of_range"
    bid = row["bid"] or 0.0
    traded = (row["last"] or 0.0) > 0 and (row["volume"] or 0) > 0
    if bid <= 0 and not traded:
        return False, "no_bid_no_trade"
    return True, None


def term_structure(con: sqlite3.Connection, ticker: str,
                   on_date: str | None = None) -> dict:
    """ATM IV per expiry from the cached chain snapshot.

    ATM = the usable CALL and PUT nearest the snapshot's spot, averaged
    when both sides pass the quality filter (they should be near-equal by
    put-call parity; a big gap is itself a data-quality smell, so the gap
    is reported). Expiries with NO usable ATM quote are excluded and
    counted, never guessed.
    """
    ticker = ticker.upper()
    on_date = on_date or latest_chain_date(con, ticker)
    out = {"ticker": ticker, "on_date": on_date, "spot": None,
           "points": [], "excluded_expiries": 0, "excluded_quotes": {}}
    if on_date is None:
        return out                       # nothing cached yet

    rows = con.execute(
        """SELECT expiry, strike, opt_type, bid, ask, last, implied_vol,
                  volume, open_interest, spot
             FROM option_chains WHERE ticker=? AND on_date=?
             ORDER BY expiry, strike""", (ticker, on_date)).fetchall()
    if not rows:
        return out
    spot = rows[0]["spot"]
    out["spot"] = spot
    if not spot:
        return out    # a snapshot with no spot can't locate ATM — refuse

    by_expiry: dict[str, list] = {}
    for r in rows:
        by_expiry.setdefault(r["expiry"], []).append(r)

    for expiry, quotes in sorted(by_expiry.items()):
        dte = (date.fromisoformat(expiry) - date.fromisoformat(on_date)).days
        if dte < 0:
            continue                     # stale snapshot rows past expiry
        usable: dict[str, sqlite3.Row] = {}
        for q in quotes:
            ok, reason = _quote_ok(q)
            if not ok:
                out["excluded_quotes"][reason] = \
                    out["excluded_quotes"].get(reason, 0) + 1
                continue
            # keep the usable quote nearest spot per side
            prev = usable.get(q["opt_type"])
            if prev is None or (abs(q["strike"] - spot)
                                < abs(prev["strike"] - spot)):
                usable[q["opt_type"]] = q
        if not usable:
            out["excluded_expiries"] += 1
            continue
        ivs = {side: q["implied_vol"] for side, q in usable.items()}
        atm_iv = sum(ivs.values()) / len(ivs)
        out["points"].append({
            "expiry": expiry, "dte": dte, "atm_iv": atm_iv,
            "sides_used": sorted(ivs),
            "call_put_iv_gap": (abs(ivs["CALL"] - ivs["PUT"])
                                if len(ivs) == 2 else None),
            "strikes_used": sorted({q["strike"] for q in usable.values()}),
        })
    return out


def interpolate_iv(points: list[dict], target_days: int) -> float | None:
    """ATM IV at `target_days` by linear interpolation in TOTAL VARIANCE
    (sigma^2 * t — see LESSON 3 for why that's the straight-line axis).
    Requires expiries BRACKETING the target: extrapolating a term
    structure invents a market that isn't quoted, so outside the quoted
    range the answer is None. An expiry exactly at target needs no
    interpolation at all.
    """
    pts = sorted((p for p in points if p["dte"] > 0), key=lambda p: p["dte"])
    for p in pts:
        if p["dte"] == target_days:
            return p["atm_iv"]
    before = [p for p in pts if p["dte"] < target_days]
    after = [p for p in pts if p["dte"] > target_days]
    if not before or not after:
        return None
    lo, hi = before[-1], after[0]
    # total variance at each node, straight line between, back to sigma
    var_lo = lo["atm_iv"] ** 2 * lo["dte"]
    var_hi = hi["atm_iv"] ** 2 * hi["dte"]
    frac = (target_days - lo["dte"]) / (hi["dte"] - lo["dte"])
    var_t = var_lo + frac * (var_hi - var_lo)
    return math.sqrt(var_t / target_days)


def term_slope(points: list[dict], back_target: int = 45) -> dict | None:
    """The inversion signal, as one number: per-day slope of ATM IV from
    the front expiry to the expiry nearest `back_target` days out.

        slope = (iv_back - iv_front) / (dte_back - dte_front)

    NEGATIVE slope = front IV above back IV = INVERTED (the earnings
    signature from LESSON 3). 45 days is the conventional anchor: far
    enough that the event premium has faded, near enough to be liquid.
    None when fewer than two usable expiries exist — a slope needs two
    points, and pretending otherwise is drawing with a ruler on one dot.
    """
    pts = sorted((p for p in points if p["dte"] > 0), key=lambda p: p["dte"])
    if len(pts) < 2:
        return None
    front = pts[0]
    back = min(pts[1:], key=lambda p: abs(p["dte"] - back_target))
    if back["dte"] == front["dte"]:
        return None    # two quotes on one date is still one point in time
    slope = ((back["atm_iv"] - front["atm_iv"])
             / (back["dte"] - front["dte"]))
    return {"slope_per_day": slope, "inverted": slope < 0,
            "front_dte": front["dte"], "front_iv": front["atm_iv"],
            "back_dte": back["dte"], "back_iv": back["atm_iv"]}


def atm_straddle_price(con: sqlite3.Connection, ticker: str,
                       expiry: str, on_date: str | None = None) -> dict | None:
    """Mid-price of the ATM straddle (nearest-spot usable call + put at a
    COMMON strike) for the expected-move comparison. Mid = (bid+ask)/2
    when both sides quote; falls back to last-traded only when the quote
    has actually traded. None when either leg lacks a usable price —
    half a straddle is not a straddle.
    """
    ticker = ticker.upper()
    on_date = on_date or latest_chain_date(con, ticker)
    if on_date is None:
        return None
    rows = con.execute(
        """SELECT strike, opt_type, bid, ask, last, implied_vol, volume,
                  open_interest, spot
             FROM option_chains
            WHERE ticker=? AND on_date=? AND expiry=?""",
        (ticker, on_date, expiry)).fetchall()
    if not rows:
        return None
    spot = rows[0]["spot"]
    if not spot:
        return None

    def leg_mid(q) -> float | None:
        if (q["bid"] or 0) > 0 and (q["ask"] or 0) > 0:
            return (q["bid"] + q["ask"]) / 2.0
        if (q["last"] or 0) > 0 and (q["volume"] or 0) > 0:
            return q["last"]
        return None

    # group by strike; a straddle needs both legs at the SAME strike
    by_strike: dict[float, dict] = {}
    for q in rows:
        ok, _ = _quote_ok(q)
        mid = leg_mid(q)
        if ok and mid is not None:
            by_strike.setdefault(q["strike"], {})[q["opt_type"]] = mid
    complete = [(abs(k - spot), k, v) for k, v in by_strike.items()
                if len(v) == 2]
    if not complete:
        return None
    _, strike, legs = min(complete)
    return {"strike": strike, "spot": spot,
            "price": legs["CALL"] + legs["PUT"],
            "call_mid": legs["CALL"], "put_mid": legs["PUT"]}


# ---------------------------------------------------------------------------
# Historical post-earnings moves (cache-only: prices + earnings_dates)
# ---------------------------------------------------------------------------

def post_earnings_moves(con: sqlite3.Connection, ticker: str,
                        asof: str | None = None) -> dict:
    """The stock's actual move across each PAST cached earnings date:

        move = adj_close(first close AFTER the date)
             / adj_close(last close BEFORE the date) - 1

    KNOWN APPROXIMATION (flagged, not hidden): without a reliable
    before/after-market timestamp, the window brackets the date from both
    sides. It always CONTAINS the reaction, at the cost of one extra
    day's ordinary drift — slightly widening the measured moves, never
    dropping the event. Pairs spanning a price-cache gap (> 7 calendar
    days) are excluded and counted, as are dates with no price coverage.

    This is the empirical half of the expected-move check: compare the
    distribution of |move| here against what the current straddle charges,
    and you can see whether the market has historically over- or
    under-priced THIS ticker's earnings.
    """
    ticker = ticker.upper()
    asof = asof or date.today().isoformat()
    out = {"rows": [], "excluded": {"no_price_coverage": 0, "cache_gap": 0}}
    dates = con.execute(
        """SELECT on_date FROM earnings_dates
           WHERE ticker=? AND on_date<? ORDER BY on_date""",
        (ticker, asof)).fetchall()
    for d in dates:
        ed = d["on_date"]
        before = con.execute(
            """SELECT on_date, adj_close FROM prices
               WHERE ticker=? AND on_date<? AND adj_close IS NOT NULL
               ORDER BY on_date DESC LIMIT 1""", (ticker, ed)).fetchone()
        after = con.execute(
            """SELECT on_date, adj_close FROM prices
               WHERE ticker=? AND on_date>? AND adj_close IS NOT NULL
               ORDER BY on_date ASC LIMIT 1""", (ticker, ed)).fetchone()
        if not before or not after:
            out["excluded"]["no_price_coverage"] += 1
            continue
        span = (date.fromisoformat(after["on_date"])
                - date.fromisoformat(before["on_date"])).days
        if span > EARNINGS_MAX_SPAN:
            out["excluded"]["cache_gap"] += 1
            continue
        out["rows"].append({
            "earnings_on": ed,
            "from": before["on_date"], "to": after["on_date"],
            "move": after["adj_close"] / before["adj_close"] - 1.0,
        })
    return out


# ---------------------------------------------------------------------------
# The combined vol context (what the journal snapshots at open/close)
# ---------------------------------------------------------------------------

def vol_context(con: sqlite3.Connection, ticker: str,
                asof: str | None = None) -> dict:
    """One read of everything the paper-trade snapshot needs, from CACHE
    ONLY (callers refresh first if they want it fresh — network and
    analysis stay separable, so tests can prove this function without
    stubbing anything).

    Two dates coexist here on purpose: RV and days-to-earnings are
    computed as of `asof` (the event being snapshotted — defaults to
    today), while IV comes from the LATEST cached chain, which may be
    older. chain_date reports that honestly; keys with None mean "not
    computable from current cache" — recorded as-is, per the snapshots
    convention (a NULL is an honest 'we tried')."""
    asof = asof or date.today().isoformat()
    ts = term_structure(con, ticker)          # latest cached chain
    slope = term_slope(ts["points"])
    ne = next_earnings(con, ticker, asof)
    return {
        "asof": asof,
        "chain_date": ts["on_date"],
        "spot": ts["spot"],
        "iv30": interpolate_iv(ts["points"], 30),
        "rv30": realized_vol(con, ticker, 30, asof),
        "term_slope": slope["slope_per_day"] if slope else None,
        "days_to_earnings": ne["days"] if ne else None,
    }
