"""Seed a DEMO ledger with fictional decisions.

Why this exists: a public repo whose app only works after importing YOUR
spreadsheet is useless to strangers (and to future-you on a new machine).
`python scripts/seed_demo.py` gives anyone a populated database in one
command — standard practice for open-source apps with private state.

Writes to the normal data dir, refusing to overwrite an existing tracker.db.
"""

from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from stocktool.db import init_db
from stocktool.config import DB_PATH

DEMO = [
    # (date, ticker, action, qty, price, conviction, thesis, discretionary)
    ("2025-01-06", "AAPL", "BUY",  10, 243.50, 4, "VALUATION",  1),
    ("2025-02-10", "NVDA", "BUY",   5, 133.10, 5, "AI_COMPUTE", 1),
    ("2025-03-03", "XOM",  "BUY",  20, 111.20, 3, "ENERGY",     1),
    ("2025-05-12", "AAPL", "SELL",  5, 212.30, 2, "VALUATION",  1),
    ("2025-06-20", "NVDA", "SELL",  5, 144.90, 3, "REBALANCE",  1),
    ("2025-07-15", "XOM",  "SELL", 20, 106.80, 1, "LIQUIDITY",  0),
]


def main() -> None:
    if DB_PATH.exists():
        sys.exit(f"Refusing to overwrite existing {DB_PATH}. "
                 "Delete it first if you really want demo data.")
    con = init_db()
    con.executemany(
        """INSERT INTO decisions (decided_on, ticker, action, qty, price,
                                  conviction, thesis, is_real,
                                  is_discretionary, source)
           VALUES (?,?,?,?,?,?,?,1,?,'demo')""",
        [(d, t, a, q, p, c, th, disc) for d, t, a, q, p, c, th, disc in DEMO])
    con.commit()
    print(f"Demo ledger created at {DB_PATH} ({len(DEMO)} decisions). "
          "Run scripts/verify.py to see FIFO in action.")


if __name__ == "__main__":
    main()
