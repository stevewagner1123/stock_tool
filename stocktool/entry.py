"""Recording a new decision — the append-only front door.

WHY THIS IS ITS OWN MODULE (three invariants live here)
-------------------------------------------------------
1. APPEND-ONLY. decisions never get edited to look smarter later. The
   insert is the only write; grading happens elsewhere, against this
   immutable record. (Corrections of typos would be a new quality_flags
   discipline — deliberately not built until you actually need it.)

2. EVERY DECISION GETS A SNAPSHOT ATTEMPT. The caller can't forget,
   because it's not the caller's job — record_decision() does it. This is
   the "snapshots start day one" principle enforced structurally rather
   than by memory.

3. EVERY SELL GETS A PROCEEDS-LINK STUB. A new sell immediately enters
   the review queue as UNKNOWN->CASH unless you route it at entry time.
   No sell can silently escape the "what did the money do next" question
   — the schema's whole reason for existing.

After the insert we re-run FIFO so lots/closures stay current. That's
cheap at this ledger size and keeps 'derived state' honestly derived.
"""

from __future__ import annotations
import sqlite3
from datetime import date as _date

from stocktool import marketdata
from stocktool.lotmatch import run_fifo


def thesis_vocab(con: sqlite3.Connection) -> list[str]:
    return [r["thesis"] for r in
            con.execute("SELECT thesis FROM vocab ORDER BY thesis")]


def record_decision(
    con: sqlite3.Connection,
    *,
    ticker: str,
    action: str,                 # 'BUY' | 'SELL'
    qty: float,
    price: float,
    decided_on: str | None = None,
    conviction: int | None = None,
    thesis: str | None = None,
    horizon: str | None = None,  # 'DAYS' | 'MONTHS' | 'YEARS'
    note: str | None = None,
    is_real: bool = True,
    is_discretionary: bool = True,
    capture_snapshot: bool = True,
    proceeds_kind: str | None = None,        # optional immediate routing
    proceeds_dest_id: int | None = None,
) -> int:
    """Insert one decision; returns its id. Raises ValueError on bad input
    (the UI shows the message instead of writing garbage)."""
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Ticker is required.")
    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")
    if qty <= 0 or price <= 0:
        raise ValueError("Quantity and price must be positive.")
    decided_on = decided_on or _date.today().isoformat()

    # Grow the controlled vocabulary from use, not from schema migrations.
    if thesis:
        con.execute("INSERT OR IGNORE INTO vocab (thesis) VALUES (?)", (thesis,))

    cur = con.execute(
        """INSERT INTO decisions
           (decided_on, ticker, action, qty, price, conviction, thesis,
            horizon, note, is_real, is_discretionary, source)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,'app')""",
        (decided_on, ticker, action, qty, price, conviction, thesis,
         horizon, note, int(is_real), int(is_discretionary)),
    )
    decision_id = cur.lastrowid

    if action == "SELL" and is_real:
        if proceeds_kind:  # user routed the money at entry time — best case
            dest = proceeds_dest_id if proceeds_kind == "DECISION" else None
            con.execute(
                """INSERT INTO proceeds_links
                   (sell_decision_id, destination_kind, dest_decision_id, confidence)
                   VALUES (?,?,?,'CONFIRMED')""",
                (decision_id, proceeds_kind, dest),
            )
        else:              # otherwise it joins the review queue
            con.execute(
                """INSERT INTO proceeds_links
                   (sell_decision_id, destination_kind, confidence)
                   VALUES (?,'CASH','UNKNOWN')""",
                (decision_id,),
            )

    con.commit()

    if capture_snapshot and is_real:
        # Best-effort by design: a decision must never fail to record
        # because Yahoo is down. NULLs in the snapshot row = fetch failed.
        snap = marketdata.compute_snapshot(ticker)
        marketdata.save_snapshot(con, decision_id, snap)

    run_fifo(con)  # rebuild derived state (lots/closures)
    return decision_id
