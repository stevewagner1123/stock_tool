"""Market data: the price cache and the decision-time snapshot.

LESSON 1 — WHY THERE ARE TWO CLOSING PRICES
-------------------------------------------
`close` is what the tape printed at 4pm. `adj_close` is that number
rewritten backward in time every time a split or dividend happens, so that
percent changes across those events are meaningful. Example: a 2-for-1
split halves the price overnight; raw close says "-50% day", adj_close
says "0%". Rules of thumb we follow everywhere:

  * Computing RETURNS across time  -> adj_close (else splits/divs lie to you)
  * Comparing to YOUR fill price   -> close (your broker filled you at the
                                     real tape price of that day)

The subtle trap: adj_close for a given historical date CHANGES whenever a
new dividend is paid — it's a moving target. That's why we store both and
why refreshing history occasionally is legitimate, not paranoia.

LESSON 2 — WHY A CACHE AT ALL
-----------------------------
yfinance scrapes Yahoo's endpoints: it's free, unofficial, rate-limited,
and occasionally down. Analysis must never depend on the network being up.
So the network touches ONLY this module, everything else reads the
`prices` table, and a failed fetch degrades to "cache is a bit stale"
instead of "app is broken."

LESSON 3 — WHY SNAPSHOTS CAN'T WAIT
-----------------------------------
mom_30d/mom_90d/pct_off_52w_high are computable later from price history.
But capturing them AT decision time costs nothing and guarantees the
regression features exist even if Yahoo's history for a ticker changes or
disappears (delistings do this!). VIX/SPY-at-decision are trivially
backfillable for a DATE — but the discipline of writing the snapshot row
when the decision row is written means no decision ever lacks features.
One INSERT, zero regrets.

All fetch functions are best-effort: they return what they got and never
raise on network failure. The UI shows what's missing instead of crashing.
"""

from __future__ import annotations
import sqlite3
from datetime import date, timedelta


def _yf():
    """Import yfinance lazily so pure-logic tests never touch the network
    stack, and so the app still opens if yfinance is missing/broken."""
    import yfinance
    return yfinance


# ---------------------------------------------------------------------------
# Price cache
# ---------------------------------------------------------------------------

def refresh_prices(
    con: sqlite3.Connection,
    tickers: list[str],
    lookback_days: int = 400,
) -> dict:
    """Pull daily history for `tickers` into the prices table.

    400 days of lookback covers the 52-week-high window with margin.
    Upsert (INSERT OR REPLACE) because adj_close legitimately changes
    (see LESSON 1). Returns a report dict for the UI to display.
    """
    report = {"ok": [], "failed": [], "rows": 0}
    start = (date.today() - timedelta(days=lookback_days)).isoformat()
    for t in tickers:
        try:
            df = _yf().Ticker(t).history(start=start, auto_adjust=False)
            if df.empty:
                report["failed"].append(t)
                continue
            for idx, row in df.iterrows():
                con.execute(
                    """INSERT OR REPLACE INTO prices
                       (ticker, on_date, close, adj_close) VALUES (?,?,?,?)""",
                    (t, idx.date().isoformat(),
                     float(row["Close"]),
                     float(row.get("Adj Close", row["Close"]))),
                )
                report["rows"] += 1
            report["ok"].append(t)
        except Exception:
            report["failed"].append(t)
    con.commit()
    return report


def full_history_lookback(con: sqlite3.Connection, minimum: int = 400) -> int:
    """Days of lookback that re-fetch EVERY row the cache could hold.

    Why not just the recent past? A dividend rescales the whole adj_close
    history before it. Refresh only a recent window and the older rows keep
    the old scale, leaving a fake price jump at the window's edge that
    leaks into any return computed across it.

    Covers the oldest cached price, and the first decision plus 10 days so
    that a first trade near a weekend or holiday still has a prior close.
    The cached date gets NO padding: each run would then fetch older rows
    than the last, and the window would creep back forever.
    """
    def days_since(sql: str) -> int:
        first = con.execute(sql).fetchone()[0]
        return (date.today() - date.fromisoformat(first)).days if first else 0

    return max(minimum,
               days_since("SELECT MIN(decided_on) FROM decisions") + 10,
               days_since("SELECT MIN(on_date) FROM prices"))


def latest_cached(con: sqlite3.Connection, ticker: str) -> sqlite3.Row | None:
    return con.execute(
        """SELECT on_date, close, adj_close FROM prices
           WHERE ticker=? ORDER BY on_date DESC LIMIT 1""",
        (ticker,),
    ).fetchone()


def open_tickers(con: sqlite3.Connection) -> list[str]:
    """Tickers with shares still open — the default refresh set, plus SPY
    (the benchmark is a first-class citizen of the cache)."""
    rows = con.execute(
        "SELECT DISTINCT ticker FROM lots WHERE remaining_qty > 1e-9"
    ).fetchall()
    ts = sorted({r["ticker"] for r in rows} | {"SPY"})
    return ts


# ---------------------------------------------------------------------------
# Decision-time snapshot
# ---------------------------------------------------------------------------

def compute_snapshot(ticker: str) -> dict:
    """Fetch live context for a decision being made RIGHT NOW.

    Returns whatever it could get; keys with None mean 'fetch failed'.
    Momentum definitions (also the regression features later):
      mom_30d          = price today / price ~30 calendar days ago - 1
      mom_90d          = same over ~90 days
      pct_off_52w_high = price today / max(price, 52 weeks) - 1  (<= 0)
    Calendar days, not trading days — simpler, and the regression only
    cares that the definition is CONSISTENT, not which convention you pick.
    """
    snap = {"spy_close": None, "vix_close": None,
            "mom_30d": None, "mom_90d": None, "pct_off_52w_high": None}
    try:
        yf = _yf()
    except Exception:
        return snap

    def last_close(symbol: str) -> float | None:
        try:
            h = yf.Ticker(symbol).history(period="5d", auto_adjust=False)
            return float(h["Close"].iloc[-1]) if not h.empty else None
        except Exception:
            return None

    snap["spy_close"] = last_close("SPY")
    snap["vix_close"] = last_close("^VIX")

    try:
        h = yf.Ticker(ticker).history(period="1y", auto_adjust=False)
        if not h.empty:
            px = h["Close"]
            now = float(px.iloc[-1])
            for key, days in (("mom_30d", 30), ("mom_90d", 90)):
                cutoff = px.index[-1] - timedelta(days=days)
                past = px[px.index <= cutoff]
                if not past.empty:
                    snap[key] = now / float(past.iloc[-1]) - 1.0
            snap["pct_off_52w_high"] = now / float(px.max()) - 1.0
    except Exception:
        pass
    return snap


def save_snapshot(con: sqlite3.Connection, decision_id: int, snap: dict) -> None:
    """Write the snapshot row even if partially empty: a row with NULLs is
    a recorded 'we tried' and can be repaired; a missing row is ambiguous."""
    con.execute(
        """INSERT OR REPLACE INTO snapshots
           (decision_id, spy_close, vix_close, mom_30d, mom_90d, pct_off_52w_high)
           VALUES (?,?,?,?,?,?)""",
        (decision_id, snap.get("spy_close"), snap.get("vix_close"),
         snap.get("mom_30d"), snap.get("mom_90d"),
         snap.get("pct_off_52w_high")),
    )
    con.commit()
