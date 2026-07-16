"""The options paper-trade journal — entry.py's invariants, applied to legs.

WHY A JOURNAL AND NOT A BACKTESTER
----------------------------------
The Phase 6 charter is an ANALYZER: reproduce the vol signals yourself,
log the hypothetical trade you would have made, then grade it against
what actually happened — the same decision-journaling loop as the stock
ledger, minus real dollars. There is deliberately no order path, no
broker connection, and no is_real flag to flip: every row in
option_paper_trades is paper by construction, and this module refuses to
grow execution features.

THE INVARIANTS (same shape as entry.py's three)
-----------------------------------------------
1. VALIDATED AT THE DOOR. A mislabeled structure (a "STRADDLE" whose legs
   are two calls) would silently poison every later grouping by strategy,
   so leg geometry is checked against the declared strategy and garbage
   is rejected with the reason named.
2. EVERY OPEN AND EVERY CLOSE GETS A VOL-SNAPSHOT ATTEMPT. The quantity
   being bet on in a vol trade is the IV, and IV-before minus IV-after
   (the crush) cannot be reconstructed later — Phase 2's snapshot lesson,
   twice per trade. Snapshots read the CACHE only; callers refresh the
   chain first if they want freshness. A row of NULLs is a recorded
   "we tried."
3. LEGS ARE ROWS, NOT A BLOB. One option_legs row per leg, so SQL can
   answer structural questions without parsing anything.

SIGN CONVENTION (restated from schema.sql because it's the classic bug)
-----------------------------------------------------------------------
open_cost   = net dollars PAID to open   (credit received -> negative)
close_value = net dollars RECEIVED closing (paid to close -> negative)
P&L = close_value - open_cost, computed at read time, never stored.
Both are whole-position dollars — quantity and the x100 contract
multiplier are already inside them.
"""

from __future__ import annotations
import sqlite3
from datetime import date as _date

from stocktool import optionsdata

STRATEGIES = ("CALENDAR", "STRADDLE", "STRANGLE", "VERTICAL",
              "IRON_CONDOR", "SINGLE_LEG")

LEG_FIELDS = ("opt_type", "side", "qty", "strike", "expiry")


def _validate_legs(strategy: str, legs: list[dict]) -> None:
    """Reject structures whose legs contradict their label — invariant 1.

    The checks encode each structure's DEFINITION, which is half the
    teaching value of writing them out:
      SINGLE_LEG   one leg.
      VERTICAL     two legs, same type + expiry, different strikes.
      STRADDLE     a call and a put, same strike + expiry.
      STRANGLE     a call and a put, same expiry, different strikes.
      CALENDAR     two legs, same type + strike, DIFFERENT expiries —
                   the whole trade is the time axis.
      IRON_CONDOR  four legs, one expiry: a put spread below and a call
                   spread above (2 puts + 2 calls, all strikes distinct).
    """
    for i, leg in enumerate(legs):
        missing = [f for f in LEG_FIELDS if leg.get(f) in (None, "")]
        if missing:
            raise ValueError(f"leg {i + 1} missing {', '.join(missing)}")
        if leg["opt_type"] not in ("CALL", "PUT"):
            raise ValueError(f"leg {i + 1}: opt_type must be CALL or PUT")
        if leg["side"] not in ("LONG", "SHORT"):
            raise ValueError(f"leg {i + 1}: side must be LONG or SHORT")
        if leg["qty"] <= 0 or leg["strike"] <= 0:
            raise ValueError(f"leg {i + 1}: qty and strike must be positive")

    n = len(legs)
    types = sorted(l["opt_type"] for l in legs)
    strikes = [l["strike"] for l in legs]
    expiries = {l["expiry"] for l in legs}

    def need(cond: bool, what: str):
        if not cond:
            raise ValueError(f"{strategy} must be {what} — "
                             "relabel the strategy or fix the legs.")

    if strategy == "SINGLE_LEG":
        need(n == 1, "exactly one leg")
    elif strategy == "VERTICAL":
        need(n == 2 and types[0] == types[1] and len(expiries) == 1
             and strikes[0] != strikes[1],
             "two same-type, same-expiry legs at different strikes")
    elif strategy == "STRADDLE":
        need(n == 2 and types == ["CALL", "PUT"] and len(expiries) == 1
             and strikes[0] == strikes[1],
             "one call + one put at the same strike and expiry")
    elif strategy == "STRANGLE":
        need(n == 2 and types == ["CALL", "PUT"] and len(expiries) == 1
             and strikes[0] != strikes[1],
             "one call + one put, same expiry, different strikes")
    elif strategy == "CALENDAR":
        need(n == 2 and types[0] == types[1] and strikes[0] == strikes[1]
             and len(expiries) == 2,
             "two same-type, same-strike legs at different expiries")
    elif strategy == "IRON_CONDOR":
        need(n == 4 and types == ["CALL", "CALL", "PUT", "PUT"]
             and len(expiries) == 1 and len(set(strikes)) == 4,
             "two calls + two puts, one expiry, four distinct strikes")
    else:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")


def open_paper_trade(
    con: sqlite3.Connection,
    *,
    ticker: str,
    strategy: str,
    legs: list[dict],            # each: opt_type, side, qty, strike, expiry,
                                 #       optional entry_price (per share)
    open_cost: float,            # whole-position dollars, sign per module doc
    thesis: str | None = None,
    conviction: int | None = None,
    note: str | None = None,
    opened_on: str | None = None,
    capture_context: bool = True,
) -> int:
    """Log a hypothetical options position; returns its id.
    Raises ValueError on bad input (the UI shows the message instead of
    writing garbage)."""
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Ticker is required.")
    if not legs:
        raise ValueError("At least one leg is required.")
    _validate_legs(strategy, legs)
    opened_on = opened_on or _date.today().isoformat()

    # Same shared vocabulary as stock decisions — one thesis language.
    if thesis:
        con.execute("INSERT OR IGNORE INTO vocab (thesis) VALUES (?)",
                    (thesis,))

    cur = con.execute(
        """INSERT INTO option_paper_trades
           (opened_on, ticker, strategy, thesis, conviction, note, open_cost)
           VALUES (?,?,?,?,?,?,?)""",
        (opened_on, ticker, strategy, thesis, conviction, note, open_cost))
    trade_id = cur.lastrowid
    for leg in legs:
        con.execute(
            """INSERT INTO option_legs
               (trade_id, opt_type, side, qty, strike, expiry, entry_price)
               VALUES (?,?,?,?,?,?,?)""",
            (trade_id, leg["opt_type"], leg["side"], leg["qty"],
             leg["strike"], leg["expiry"], leg.get("entry_price")))
    con.commit()

    if capture_context:
        _snapshot(con, trade_id, "OPEN", ticker, opened_on)
    return trade_id


def close_paper_trade(
    con: sqlite3.Connection,
    trade_id: int,
    *,
    close_value: float,          # whole-position dollars received
    closed_on: str | None = None,
    note: str | None = None,
    capture_context: bool = True,
) -> None:
    """Close an open paper trade. The close is the ONE update this table
    allows (filling in the outcome of an existing row, never rewriting
    the decision itself — opened_on/legs/thesis stay immutable)."""
    row = con.execute("SELECT * FROM option_paper_trades WHERE id=?",
                      (trade_id,)).fetchone()
    if row is None:
        raise ValueError(f"No paper trade #{trade_id}.")
    if row["closed_on"] is not None:
        raise ValueError(f"Paper trade #{trade_id} already closed on "
                         f"{row['closed_on']}.")
    closed_on = closed_on or _date.today().isoformat()
    if closed_on < row["opened_on"]:
        raise ValueError("Close date precedes open date.")
    con.execute(
        """UPDATE option_paper_trades
           SET closed_on=?, close_value=?, close_note=? WHERE id=?""",
        (closed_on, close_value, note, trade_id))
    con.commit()

    if capture_context:
        _snapshot(con, trade_id, "CLOSE", row["ticker"], closed_on)


def _snapshot(con: sqlite3.Connection, trade_id: int, taken_at: str,
              ticker: str, on_date: str) -> None:
    """Invariant 2: write the vol-context row even if every value is None
    (a recorded 'we tried'). Cache-only read — see optionsdata.vol_context."""
    ctx = optionsdata.vol_context(con, ticker, on_date)
    con.execute(
        """INSERT OR REPLACE INTO option_vol_snapshots
           (trade_id, taken_at, on_date, spot, iv30, rv30, term_slope,
            days_to_earnings)
           VALUES (?,?,?,?,?,?,?,?)""",
        (trade_id, taken_at, on_date, ctx["spot"], ctx["iv30"], ctx["rv30"],
         ctx["term_slope"], ctx["days_to_earnings"]))
    con.commit()


# ---------------------------------------------------------------------------
# Reading it back
# ---------------------------------------------------------------------------

def list_trades(con: sqlite3.Connection, open_only: bool = False) -> list[dict]:
    """Trades newest-first, each with its legs attached (rows, not blobs,
    joined back into a shape the UI can render directly)."""
    where = "WHERE closed_on IS NULL" if open_only else ""
    trades = [dict(r) for r in con.execute(
        f"SELECT * FROM option_paper_trades {where} ORDER BY opened_on DESC, id DESC")]
    for t in trades:
        t["legs"] = [dict(r) for r in con.execute(
            "SELECT * FROM option_legs WHERE trade_id=? ORDER BY id",
            (t["id"],))]
    return trades


def grade_trades(con: sqlite3.Connection) -> dict:
    """The scorecard for CLOSED paper trades.

    Two grades per trade, because a vol trade has two claims in it:
      * P&L (close_value - open_cost) — did the position make money?
      * IV CRUSH (open iv30 - close iv30) — did the MECHANISM you were
        betting on actually fire? A short-vol trade that profited while
        IV *rose* won by accident (direction bailed it out); one that
        lost small while IV collapsed had the right thesis and bad
        structure. Separating the two is the whole point of grading.

    Trades whose snapshots lack iv30 on either end get pnl only, with
    iv_crush = None — a missing number stays missing (design rule #3),
    and the missing-crush count is reported.
    """
    out = {"rows": [], "n_open": 0, "missing_crush": 0}
    snaps: dict[tuple[int, str], sqlite3.Row] = {
        (r["trade_id"], r["taken_at"]): r
        for r in con.execute("SELECT * FROM option_vol_snapshots")}
    for t in list_trades(con):
        if t["closed_on"] is None:
            out["n_open"] += 1
            continue
        so = snaps.get((t["id"], "OPEN"))
        sc = snaps.get((t["id"], "CLOSE"))
        iv_open = so["iv30"] if so else None
        iv_close = sc["iv30"] if sc else None
        crush = (iv_open - iv_close) if (iv_open is not None
                                         and iv_close is not None) else None
        if crush is None:
            out["missing_crush"] += 1
        days = (_date.fromisoformat(t["closed_on"])
                - _date.fromisoformat(t["opened_on"])).days
        # did a cached earnings date fall inside the holding window?
        er = con.execute(
            """SELECT COUNT(*) c FROM earnings_dates
               WHERE ticker=? AND on_date>=? AND on_date<=?""",
            (t["ticker"], t["opened_on"], t["closed_on"])).fetchone()
        out["rows"].append({
            "id": t["id"], "ticker": t["ticker"], "strategy": t["strategy"],
            "opened_on": t["opened_on"], "closed_on": t["closed_on"],
            "days_held": days,
            "thesis": t["thesis"], "conviction": t["conviction"],
            "open_cost": t["open_cost"], "close_value": t["close_value"],
            "pnl": t["close_value"] - t["open_cost"],
            "iv30_open": iv_open, "iv30_close": iv_close,
            "iv_crush": crush,
            "held_through_earnings": er["c"] > 0,
            "n_legs": len(t["legs"]),
        })
    return out
