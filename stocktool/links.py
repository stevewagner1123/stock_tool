"""Proceeds-link review engine — the logic behind Phase 2's first screen.

WHY THIS SCREEN EXISTS (and why it comes before any chart)
----------------------------------------------------------
The rotation scorecard grades a sell against what the money DID NEXT.
The migration could only guess at "did next": it linked same-day buys
(confidence=INFERRED) and defaulted everything else to CASH
(confidence=UNKNOWN). If we computed rotation grades on top of guesses,
we'd be doing statistics on unverified data — the exact failure mode of
the old spreadsheet, just better dressed. So the queue drains first.
Confirmed links are permanent evidence; everything downstream trusts them.

WHY THE LOGIC LIVES HERE AND NOT IN app.py
------------------------------------------
Streamlit reruns the whole app script on every interaction. Code inside
app.py is (a) re-executed constantly, (b) entangled with widget state,
and (c) untestable without a browser. Code here runs once per call, takes
a connection, returns rows, and is provable with pytest (see
tests/test_links.py). The UI becomes a dumb skin — which is what lets us
swap Streamlit for FastAPI/React in Phase 7 without touching the brain.

DESIGN NOTES
------------
* Candidate destinations: we suggest BUYs within a +/- window of the sell
  date (default 7 days). Same-day rotation is the common case, but people
  also sell Monday and deploy Wednesday; a window catches that. The window
  is a UI convenience, not a rule — you can link any decision.
* One sell can fund several buys. `amount` says how many dollars went
  where; NULL means "all of it". Splitting is supported via add_link().
* We UPDATE the existing link row on confirm rather than insert-and-
  delete: proceeds_links is working state, not append-only history.
  (decisions is the append-only table; links are our current best map
  of money flow and are allowed to be corrected.)
"""

from __future__ import annotations
import sqlite3
from datetime import date, timedelta

VALID_KINDS = ("DECISION", "CASH", "EXTERNAL")


def pending_links(con: sqlite3.Connection) -> list[sqlite3.Row]:
    """Everything not yet CONFIRMED, oldest sell first (drain chronologically:
    earlier links give context for later ones)."""
    return con.execute(
        """SELECT p.id AS link_id, p.confidence, p.destination_kind,
                  p.dest_decision_id, p.amount,
                  s.id AS sell_id, s.decided_on, s.ticker,
                  s.qty, s.price, s.qty * s.price AS proceeds,
                  s.thesis_raw, s.note,
                  b.ticker AS dest_ticker, b.decided_on AS dest_date
           FROM proceeds_links p
           JOIN decisions s ON s.id = p.sell_decision_id
           LEFT JOIN decisions b ON b.id = p.dest_decision_id
           WHERE p.confidence != 'CONFIRMED'
           ORDER BY s.decided_on, s.id"""
    ).fetchall()


def queue_stats(con: sqlite3.Connection) -> dict:
    row = con.execute(
        """SELECT
             SUM(CASE WHEN confidence='INFERRED' THEN 1 ELSE 0 END) AS inferred,
             SUM(CASE WHEN confidence='UNKNOWN'  THEN 1 ELSE 0 END) AS unknown,
             SUM(CASE WHEN confidence='CONFIRMED' THEN 1 ELSE 0 END) AS confirmed
           FROM proceeds_links"""
    ).fetchone()
    return {k: row[k] or 0 for k in row.keys()}


def candidate_destinations(
    con: sqlite3.Connection, sell_id: int, window_days: int = 7
) -> list[sqlite3.Row]:
    """BUY decisions near the sell date — the likely places the money went.

    Excludes hypothetical trades (paper buys can't consume real proceeds).
    Sorted by |date distance|, so the same-day rotation appears first.
    """
    sell = con.execute(
        "SELECT decided_on FROM decisions WHERE id=?", (sell_id,)
    ).fetchone()
    if sell is None:
        return []
    d = date.fromisoformat(sell["decided_on"])
    lo = (d - timedelta(days=window_days)).isoformat()
    hi = (d + timedelta(days=window_days)).isoformat()
    return con.execute(
        """SELECT id, decided_on, ticker, qty, price, qty*price AS cost,
                  ABS(julianday(decided_on) - julianday(?)) AS dist
           FROM decisions
           WHERE action='BUY' AND is_real=1
             AND decided_on BETWEEN ? AND ?
           ORDER BY dist, decided_on""",
        (sell["decided_on"], lo, hi),
    ).fetchall()


def resolve_link(
    con: sqlite3.Connection,
    link_id: int,
    destination_kind: str,
    dest_decision_id: int | None = None,
    amount: float | None = None,
    estimated: bool = False,
) -> None:
    """Confirm (or correct) one link. This is the moment a guess becomes
    evidence — after this, the rotation scorecard is allowed to use it.
    `estimated` marks an amount that was apportioned rather than known."""
    if destination_kind not in VALID_KINDS:
        raise ValueError(f"destination_kind must be one of {VALID_KINDS}")
    if destination_kind == "DECISION" and dest_decision_id is None:
        raise ValueError("DECISION links need a dest_decision_id")
    if destination_kind != "DECISION":
        dest_decision_id = None  # keep the row internally consistent
    con.execute(
        """UPDATE proceeds_links
           SET destination_kind=?, dest_decision_id=?, amount=?,
               amount_estimated=?,
               confidence='CONFIRMED'
           WHERE id=?""",
        (destination_kind, dest_decision_id, amount, int(estimated), link_id),
    )
    con.commit()


def add_link(
    con: sqlite3.Connection,
    sell_decision_id: int,
    destination_kind: str,
    dest_decision_id: int | None = None,
    amount: float | None = None,
    estimated: bool = False,
) -> int:
    """Extra link row for split proceeds (one sell funding several buys)."""
    if destination_kind not in VALID_KINDS:
        raise ValueError(f"destination_kind must be one of {VALID_KINDS}")
    cur = con.execute(
        """INSERT INTO proceeds_links
           (sell_decision_id, destination_kind, dest_decision_id, amount,
            amount_estimated, confidence)
           VALUES (?,?,?,?,?,'CONFIRMED')""",
        (sell_decision_id, destination_kind,
         dest_decision_id if destination_kind == "DECISION" else None,
         amount, int(estimated)),
    )
    con.commit()
    return cur.lastrowid
