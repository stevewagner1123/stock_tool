"""FIFO lot matching — the accounting heart of the tool.

THE PROBLEM (why your sheet couldn't compute realized returns)
--------------------------------------------------------------
A "return" needs two prices: what you paid and what you received. But you
bought QS four times at four prices. When you sell 10 shares of QS, which
purchase price applies? Without a matching rule the question has no answer,
and your sheet dodged it by (incorrectly) using the CURRENT price for
everything.

THE RULE
--------
FIFO (First In, First Out): a sell consumes shares from the OLDEST open lot
first. It's the IRS default for stocks and what most brokers report unless
you elect specific-lot identification. Deterministic, order-dependent, simple.

THE ALGORITHM
-------------
Process all decisions in chronological order (row order breaks same-day ties,
since your sheet preserves entry order):

  BUY  -> open a new lot (qty, cost basis = price)
  SELL -> walk open lots for that ticker oldest-first, consuming
          remaining_qty until the sell is filled. Each (sell, lot) pair
          becomes a "closure" row.

  If a sell needs more shares than all open lots hold, the surplus came from
  a position you owned before record-keeping began. We synthesize a
  "baseline" lot with UNKNOWN cost basis so the books balance, and flag the
  decision ORPHAN_SELL. Unknown-basis closures are excluded from return math
  — an honest "can't know" beats a fabricated number.

This module is pure logic: no Streamlit, no network. That separation is what
makes it unit-testable and reusable when the UI changes.
"""

from __future__ import annotations
import sqlite3


def run_fifo(con: sqlite3.Connection) -> dict:
    """Rebuild lots + closures from the decisions table.

    Destructive-and-replay: we wipe derived tables and reconstruct them from
    the append-only decisions log. Because decisions are the single source of
    truth, derived state can always be regenerated — same philosophy as
    event sourcing, or `git log` vs the working tree.
    """
    cur = con.cursor()
    cur.execute("DELETE FROM closures")
    cur.execute("DELETE FROM lots")

    stats = {"lots_opened": 0, "closures": 0, "baseline_lots": 0, "orphan_sells": []}

    decisions = cur.execute(
        """SELECT id, decided_on, ticker, action, qty, price, is_real, source_row
           FROM decisions
           WHERE is_real = 1                 -- hypotheticals don't move shares
           ORDER BY decided_on, source_row, id"""
    ).fetchall()

    # open_lots[ticker] = list of [lot_id, remaining_qty], oldest first
    open_lots: dict[str, list[list]] = {}

    for d in decisions:
        tkr = d["ticker"]
        if d["action"] == "BUY":
            cur.execute(
                """INSERT INTO lots (buy_decision_id, ticker, opened_on, qty,
                                     cost_basis, remaining_qty, is_baseline)
                   VALUES (?,?,?,?,?,?,0)""",
                (d["id"], tkr, d["decided_on"], d["qty"], d["price"], d["qty"]),
            )
            open_lots.setdefault(tkr, []).append([cur.lastrowid, d["qty"]])
            stats["lots_opened"] += 1
            continue

        # ---- SELL: consume oldest lots first ----
        need = d["qty"]
        queue = open_lots.setdefault(tkr, [])
        while need > 1e-9 and queue:
            lot_id, avail = queue[0]
            take = min(need, avail)
            cur.execute(
                """INSERT INTO closures (sell_decision_id, lot_id, qty, sell_price)
                   VALUES (?,?,?,?)""",
                (d["id"], lot_id, take, d["price"]),
            )
            stats["closures"] += 1
            need -= take
            queue[0][1] -= take
            cur.execute("UPDATE lots SET remaining_qty = ? WHERE id = ?",
                        (queue[0][1], lot_id))
            if queue[0][1] <= 1e-9:
                queue.pop(0)

        if need > 1e-9:
            # Shortfall: shares from before the record began -> baseline lot.
            cur.execute(
                """INSERT INTO lots (buy_decision_id, ticker, opened_on, qty,
                                     cost_basis, remaining_qty, is_baseline)
                   VALUES (NULL,?,?,?,NULL,0,1)""",
                (tkr, d["decided_on"], need),
            )
            cur.execute(
                """INSERT INTO closures (sell_decision_id, lot_id, qty, sell_price)
                   VALUES (?,?,?,?)""",
                (d["id"], cur.lastrowid, need, d["price"]),
            )
            stats["baseline_lots"] += 1
            stats["closures"] += 1
            stats["orphan_sells"].append((d["id"], tkr, round(need, 4)))
            cur.execute(
                """UPDATE decisions
                   SET quality_flags = COALESCE(quality_flags || ',', '') || 'ORPHAN_SELL'
                   WHERE id = ? AND COALESCE(quality_flags,'') NOT LIKE '%ORPHAN_SELL%'""",
                (d["id"],),
            )

    con.commit()
    return stats
