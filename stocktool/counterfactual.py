"""Counterfactual grading — separating good decisions from lucky outcomes.

THE CORE IDEA
-------------
A raw return grades an OUTCOME. A decision is graded by comparison to the
road not taken, measured over the IDENTICAL window with the IDENTICAL
dollars. Three counterfactuals cover the decision space:

  BUY grade   : your return vs SPY's return over your exact holding
                window ("alpha"). Beat the boring default or you paid
                effort and risk for nothing.
  SELL grades : (1) vs HOLDING to today  -> gain forfeited / loss avoided
                (2) vs ROTATING into SPY -> was cash/whatever better than
                    the boring default?
                (3) the 30/90-day post-exit move -> pure TIMING grade,
                    and the ONLY grade a forced sell receives (needing
                    cash for a wedding is not an investment opinion).
  ROTATION    : for a CONFIRMED sell->buy link, destination's return
                since the rotation vs the sold ticker's return since the
                rotation. Positive = the money moved to a better home.
                Split sells are graded once, weighted by dollars.
                This is the "no decision in a vacuum" requirement, now a
                number.

HONESTY RULES (enforced in code, not in prose)
----------------------------------------------
* adj_close for all cross-time comparisons (splits/dividends counted);
  raw close only when comparing to YOUR fill.
* Unknown-basis closures are EXCLUDED, never guessed (design rule #3).
* Rotation rows come ONLY from confidence='CONFIRMED' links — the Phase 2
  queue was the gate; this module is what it was guarding.
* Missing price data -> row is skipped and COUNTED in a coverage report.
  A metric that silently shrinks its own denominator is lying; ours
  announces what it couldn't see.

All functions read the prices CACHE only — no network here, ever.
"""

from __future__ import annotations
import sqlite3
from datetime import date, timedelta


# ---------------------------------------------------------------------------
# Price lookups (cache-only)
# ---------------------------------------------------------------------------

def px(con: sqlite3.Connection, ticker: str, on: str,
       col: str = "adj_close", tolerance_days: int = 5) -> float | None:
    """Adjusted close on `on`, or the nearest PRIOR trading day within
    tolerance. Weekends/holidays make exact-date lookups fail ~30% of the
    time; 'most recent price as of that date' is the standard fix. Prior
    only — using the NEXT day's price would peek into the future."""
    lo = (date.fromisoformat(on) - timedelta(days=tolerance_days)).isoformat()
    row = con.execute(
        f"""SELECT {col} AS p FROM prices
            WHERE ticker=? AND on_date<=? AND on_date>=? AND {col} IS NOT NULL
            ORDER BY on_date DESC LIMIT 1""",
        (ticker, on, lo),
    ).fetchone()
    return float(row["p"]) if row else None


def window_return(con: sqlite3.Connection, ticker: str,
                  start: str, end: str) -> float | None:
    p0, p1 = px(con, ticker, start), px(con, ticker, end)
    return (p1 / p0 - 1.0) if (p0 and p1) else None


def latest_date(con: sqlite3.Connection, ticker: str = "SPY") -> str | None:
    r = con.execute("SELECT MAX(on_date) d FROM prices WHERE ticker=?",
                    (ticker,)).fetchone()
    return r["d"]


# ---------------------------------------------------------------------------
# BUY grading: per-closure alpha vs SPY over the identical window
# ---------------------------------------------------------------------------

def grade_closures(con: sqlite3.Connection) -> dict:
    """One row per known-basis closure with its SPY counterfactual.

    NOTE the comparison choice: YOUR return uses your actual fills
    (cost_basis -> sell_price); SPY's uses adj_close over the same dates.
    Mildly inconsistent (your side ignores your own dividends) but honest
    about what the ledger actually knows — dividend tracking is future
    homework, and pretending otherwise would be fabrication.
    """
    rows, skipped = [], 0
    for r in con.execute(
        """SELECT d.decided_on AS sold_on, l.opened_on, d.ticker,
                  c.qty, l.cost_basis, c.sell_price,
                  d.conviction, d.thesis, d.is_discretionary,
                  CAST(julianday(d.decided_on) - julianday(l.opened_on) AS INT) AS days
           FROM closures c
           JOIN lots l      ON l.id = c.lot_id
           JOIN decisions d ON d.id = c.sell_decision_id
           WHERE l.cost_basis IS NOT NULL AND d.is_real = 1
           ORDER BY d.decided_on"""
    ):
        my_ret = r["sell_price"] / r["cost_basis"] - 1.0
        spy = window_return(con, "SPY", r["opened_on"], r["sold_on"])
        if spy is None:
            skipped += 1
            continue
        rows.append({
            "ticker": r["ticker"], "opened_on": r["opened_on"],
            "sold_on": r["sold_on"], "days": r["days"], "qty": r["qty"],
            "ret": my_ret, "spy_ret": spy, "alpha": my_ret - spy,
            "pnl": (r["sell_price"] - r["cost_basis"]) * r["qty"],
            "conviction": r["conviction"], "thesis": r["thesis"],
            "forced": not r["is_discretionary"],
        })
    return {"rows": rows, "skipped_no_spy": skipped}


# ---------------------------------------------------------------------------
# SELL grading: the three counterfactuals
# ---------------------------------------------------------------------------

def grade_sells(con: sqlite3.Connection) -> dict:
    """One row per SELL decision. Sign convention: every number answers
    'how many return-points did SELLING gain you?' — positive = selling
    was better than the counterfactual, negative = it cost you."""
    asof = latest_date(con)
    rows, skipped = [], 0
    for s in con.execute(
        """SELECT id, decided_on, ticker, qty, price, is_discretionary
           FROM decisions WHERE action='SELL' AND is_real=1
           ORDER BY decided_on"""
    ):
        sold_px = px(con, s["ticker"], s["decided_on"])
        item = {
            "sell_id": s["id"], "sold_on": s["decided_on"],
            "ticker": s["ticker"], "qty": s["qty"],
            "proceeds": s["qty"] * s["price"],
            "forced": not s["is_discretionary"],
            "vs_hold": None, "vs_spy": None,
            "move_30d": None, "move_90d": None,
        }
        # (1)&(2) need prices; forced sells still get them computed but the
        # UI reports only timing for them — classification, not censorship.
        if sold_px and asof:
            held = window_return(con, s["ticker"], s["decided_on"], asof)
            spy = window_return(con, "SPY", s["decided_on"], asof)
            if held is not None:
                item["vs_hold"] = -held        # stock +20% since -> -0.20
            if held is not None and spy is not None:
                item["vs_spy"] = spy - held    # SPY beat it -> positive
        # (3) timing grade: what the stock did right after you left
        for key, nd in (("move_30d", 30), ("move_90d", 90)):
            end = (date.fromisoformat(s["decided_on"])
                   + timedelta(days=nd)).isoformat()
            if asof and end <= asof:
                item[key] = window_return(con, s["ticker"],
                                          s["decided_on"], end)
        if item["vs_hold"] is None and item["move_30d"] is None:
            skipped += 1
            continue
        rows.append(item)
    return {"rows": rows, "skipped_no_prices": skipped, "asof": asof}


# ---------------------------------------------------------------------------
# ROTATION scorecard: CONFIRMED links only
# ---------------------------------------------------------------------------

def rotation_scorecard(con: sqlite3.Connection) -> dict:
    """Grade each sell ONCE: where its money went vs staying put, from the
    rotation date to today.

    A sell that funded several things gets the dollar-weighted return of its
    destinations:   dest_ret = sum(amount_i * ret_i) / sum(amount_i)
    Why weight: $30 in a loser and $830 in a winner is not a coin flip, and
    one row per destination would let a single split count many times.

    CASH counts as 0% (ignores interest). EXTERNAL dollars left investing,
    so they carry no weight; a sell that went entirely EXTERNAL has no row.

    Refused and counted, never guessed:
      unsized_splits    several destinations, at least one with no amount
      amount_mismatch   amounts don't add up to the sale (off by > 1%)
      partly_reviewed   some, but not all, of the sell's links confirmed
      skipped           price missing for the sold or a destination ticker
    """
    asof = latest_date(con)
    out = {"rows": [], "skipped": 0, "unsized_splits": 0,
           "amount_mismatch": 0, "partly_reviewed": 0, "asof": asof}
    out["pending_links"] = con.execute(
        "SELECT COUNT(*) c FROM proceeds_links WHERE confidence!='CONFIRMED'"
    ).fetchone()["c"]

    sells: dict[int, list[sqlite3.Row]] = {}
    for r in con.execute(
        """SELECT p.sell_decision_id AS sell_id, p.destination_kind AS kind,
                  p.amount, p.amount_estimated, p.confidence,
                  s.decided_on, s.ticker AS sold, s.qty*s.price AS proceeds,
                  b.ticker AS dest
           FROM proceeds_links p
           JOIN decisions s ON s.id = p.sell_decision_id
           LEFT JOIN decisions b ON b.id = p.dest_decision_id
           WHERE s.is_real=1
           ORDER BY s.decided_on, s.id, p.id"""
    ):
        sells.setdefault(r["sell_id"], []).append(r)

    for ls in sells.values():
        confirmed = [r for r in ls if r["confidence"] == "CONFIRMED"]
        if not confirmed:
            continue  # already reported through pending_links
        if len(confirmed) < len(ls):
            out["partly_reviewed"] += 1
            continue
        if all(r["kind"] == "EXTERNAL" for r in ls):
            continue  # money left investing; timing-only, graded in sells

        first = ls[0]
        proceeds = first["proceeds"]
        if len(ls) > 1 and any(r["amount"] is None for r in ls):
            out["unsized_splits"] += 1
            continue
        # A lone link with no amount means "all of it".
        amounts = [proceeds if r["amount"] is None else r["amount"]
                   for r in ls]
        if abs(sum(amounts) - proceeds) > 0.01 * proceeds:
            out["amount_mismatch"] += 1
            continue

        stay = (window_return(con, first["sold"], first["decided_on"], asof)
                if asof else None)
        parts = []
        for r, amt in zip(ls, amounts):
            if r["kind"] == "EXTERNAL":
                continue
            cash = r["kind"] == "CASH"
            ret = 0.0 if cash else (
                window_return(con, r["dest"], r["decided_on"], asof)
                if asof else None)
            parts.append({"dest": "CASH (0% approx.)" if cash else r["dest"],
                          "amount": amt, "ret": ret})
        invested = sum(p["amount"] for p in parts)
        if stay is None or any(p["ret"] is None for p in parts) \
                or invested <= 0:
            out["skipped"] += 1
            continue
        dest_ret = sum(p["amount"] * p["ret"] for p in parts) / invested
        out["rows"].append({
            "date": first["decided_on"], "sold": first["sold"],
            "dest": parts[0]["dest"] if len(parts) == 1 else " + ".join(
                f"{p['dest']} ${p['amount']:,.0f}" for p in parts),
            "parts": parts, "amount": invested,
            "estimated": any(r["amount_estimated"] for r in ls),
            "dest_ret": dest_ret, "stay_ret": stay,
            "rotation_alpha": dest_ret - stay,
        })
    return out


# ---------------------------------------------------------------------------
# Conviction calibration: is the gut a signal?
# ---------------------------------------------------------------------------

def conviction_calibration(closure_rows: list[dict]) -> list[dict]:
    """Mean alpha by conviction bucket, discretionary closures only, with
    n per bucket printed — a mean of 2 trades is an anecdote, and the UI
    must say so rather than draw an authoritative-looking bar."""
    buckets: dict[int, list[float]] = {}
    for r in closure_rows:
        if r["conviction"] is not None and not r["forced"]:
            buckets.setdefault(r["conviction"], []).append(r["alpha"])
    return [{"conviction": c, "n": len(a), "mean_alpha": sum(a) / len(a)}
            for c, a in sorted(buckets.items())]


# ---------------------------------------------------------------------------
# Portfolio TWR series (the equity curve Phase 2 refused to fake)
# ---------------------------------------------------------------------------

def portfolio_series(con: sqlite3.Connection) -> dict:
    """Daily (values, flows, dates) for returns.twr_daily().

    Flows here are TRADES at execution prices, so consumers must use
    twr_daily(..., flows_at="end") — see the convention lesson in
    returns.py (and test_flow_convention_matters for the receipts).

    Universe: non-baseline lots only (baseline = unknown basis = can't be
    curved honestly). Holdings are reconstructed by replaying lot opens
    and closure consumptions; each buy is a contribution (+cost), each
    closure a withdrawal (-proceeds). Value = shares * adj_close, forward-
    filled through non-trading days. Tickers missing from the cache are
    excluded and reported.
    """
    lots = con.execute(
        """SELECT l.id, l.ticker, l.opened_on, l.qty, l.cost_basis
           FROM lots l WHERE l.is_baseline=0"""
    ).fetchall()
    if not lots:
        return {"dates": [], "values": [], "flows": [], "excluded": []}

    closures = con.execute(
        """SELECT c.lot_id, c.qty, c.sell_price, d.decided_on
           FROM closures c JOIN decisions d ON d.id=c.sell_decision_id
           JOIN lots l ON l.id=c.lot_id WHERE l.is_baseline=0"""
    ).fetchall()

    tickers = sorted({l["ticker"] for l in lots})
    price_map: dict[str, dict[str, float]] = {}
    excluded = []
    for t in tickers:
        ps = {r["on_date"]: r["adj_close"] for r in con.execute(
            """SELECT on_date, adj_close FROM prices
               WHERE ticker=? AND adj_close IS NOT NULL""", (t,))}
        if ps:
            price_map[t] = ps
        else:
            excluded.append(t)

    start = min(l["opened_on"] for l in lots)
    end = latest_date(con) or max(l["opened_on"] for l in lots)
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    dates = [(d0 + timedelta(days=i)).isoformat()
             for i in range((d1 - d0).days + 1)]

    # events: per (date, ticker) share deltas, per date dollar flows
    share_delta: dict[str, dict[str, float]] = {}
    flow: dict[str, float] = {}
    for l in lots:
        if l["ticker"] in excluded:
            continue
        share_delta.setdefault(l["opened_on"], {}).setdefault(l["ticker"], 0.0)
        share_delta[l["opened_on"]][l["ticker"]] += l["qty"]
        flow[l["opened_on"]] = flow.get(l["opened_on"], 0.0) \
            + l["qty"] * l["cost_basis"]
    lot_tkr = {l["id"]: l["ticker"] for l in lots}
    for c in closures:
        t = lot_tkr.get(c["lot_id"])
        if t is None or t in excluded:
            continue
        share_delta.setdefault(c["decided_on"], {}).setdefault(t, 0.0)
        share_delta[c["decided_on"]][t] -= c["qty"]
        flow[c["decided_on"]] = flow.get(c["decided_on"], 0.0) \
            - c["qty"] * c["sell_price"]

    holdings = {t: 0.0 for t in price_map}
    last_px = {t: None for t in price_map}
    values, flows = [], []
    for day in dates:
        for t, dq in share_delta.get(day, {}).items():
            holdings[t] += dq
        v = 0.0
        for t, sh in holdings.items():
            if day in price_map[t]:
                last_px[t] = price_map[t][day]     # forward-fill
            if sh > 1e-9 and last_px[t]:
                v += sh * last_px[t]
        values.append(v)
        flows.append(flow.get(day, 0.0))
    return {"dates": dates, "values": values, "flows": flows,
            "excluded": excluded}


def spy_daily_returns(con: sqlite3.Connection, dates: list[str]) -> list[float]:
    """SPY simple returns aligned to the same calendar (forward-filled),
    so the two growth-of-$1 curves are computed identically — comparing a
    trading-day curve to a calendar-day curve would skew volatility."""
    ps = {r["on_date"]: r["adj_close"] for r in con.execute(
        "SELECT on_date, adj_close FROM prices WHERE ticker='SPY'")}
    series, last = [], None
    for d in dates:
        if d in ps:
            last = ps[d]
        series.append(last)
    rets = []
    for t in range(1, len(series)):
        rets.append(series[t] / series[t - 1] - 1.0
                    if series[t] and series[t - 1] else 0.0)
    return rets
