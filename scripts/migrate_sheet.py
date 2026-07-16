"""ONE-TIME migration: Stock_decision_tracker_copy.xlsx -> tracker.db

Run once, keep for provenance, never run again. Encodes every fix from the
sheet audit:

  1. Buy rows with embedded sell columns (L/M/N) are SPLIT into two
     decisions — the sheet crammed two events into one row, which is why
     "Realized Return" could never work.
  2. Free-text reasons map to a controlled thesis vocabulary
     ("Solid State" == "Solid State Battery"). Raw text is preserved in
     thesis_raw — never destroy source data during cleaning.
  3. "Wedding Funds" sells -> is_discretionary = 0 (forced; graded on
     timing only) and proceeds_links -> EXTERNAL (money left investing).
  4. Hypothetical rows -> is_real = 0 (excluded from share accounting,
     kept for the regression).
  5. Same-day sell->buy pairs get an INFERRED rotation link in
     proceeds_links: your "I usually sell one thing to buy another"
     insight. You confirm/correct these in the Phase 2 UI; sells with no
     inferable destination get destination UNKNOWN-CASH for you to review.
  6. GOOGLEFINANCE fallback values (the cached "current" prices baked into
     the exported formulas) are parked in the prices table so the app has
     a price for every ticker before yfinance ever runs.
"""

from __future__ import annotations
import re
from datetime import datetime
from pathlib import Path

import openpyxl

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from stocktool.db import init_db
from stocktool.config import DB_PATH, DATA_DIR

XLSX = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / "sheet_export.xlsx"
IMPORT_ASOF = "2026-07-14"   # cached GOOGLEFINANCE values date from export

# ---- Controlled vocabulary -------------------------------------------------
# Left: exact raw strings found in the sheet. Right: canonical thesis.
VOCAB_MAP = {
    "Solid State Battery": "BATTERY_TECH",
    "Solid State":         "BATTERY_TECH",
    "Future Genes":        "BIOTECH",
    "Biotech":             "BIOTECH",
    "AI":                  "AI_COMPUTE",
    "AI Growth?":          "AI_COMPUTE",
    "Chips":               "AI_COMPUTE",
    "Data Centers":        "AI_COMPUTE",
    "China":               "CHINA",
    "Energy":              "ENERGY",
    "Nuclear Growth":      "ENERGY",
    "Space":               "SPACE",
    "Weak Dollar":         "MACRO_HEDGE",
    "War Hedge":           "MACRO_HEDGE",
    "Interest Rates":      "RATES",
    "Price":               "VALUATION",
    "Good company":        "VALUATION",
    "Lower Expense Ratio": "REBALANCE",
    "Reallocate":          "REBALANCE",
    "Airport Outage":      "EVENT",
    "Merger":              "EVENT",
    "Deregulation":        "EVENT",
    "Trump":               "EVENT",
    "Wedding Funds":       "LIQUIDITY",
}
VOCAB_DESC = {
    "BATTERY_TECH": "Solid-state battery / EV supply chain bets",
    "BIOTECH":      "Biotech and gene editing",
    "AI_COMPUTE":   "AI, chips, data-center buildout",
    "CHINA":        "China macro / ADR exposure",
    "ENERGY":       "Energy incl. nuclear and uranium",
    "SPACE":        "Space economy",
    "MACRO_HEDGE":  "Gold, silver, dollar and war hedges",
    "RATES":        "Interest-rate-driven positioning",
    "VALUATION":    "Price/valuation looked attractive (or rich, for sells)",
    "REBALANCE":    "Portfolio housekeeping, expense ratios, reallocation",
    "EVENT":        "News/event-driven (outages, mergers, politics)",
    "LIQUIDITY":    "Needed the cash (forced, not graded as a call)",
}

GF_FALLBACK = re.compile(r",\s*([0-9.]+)\s*\)\s*$")   # trailing IFERROR fallback


def iso(v) -> str | None:
    if isinstance(v, datetime):
        return v.date().isoformat()
    return None


def main() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()          # one-time script: always build fresh
    con = init_db()
    cur = con.cursor()

    cur.executemany("INSERT INTO vocab (thesis, description) VALUES (?,?)",
                    sorted(VOCAB_DESC.items()))

    ws = openpyxl.load_workbook(XLSX)["Sheet1"]
    report = {"decisions": 0, "split_rows": [], "price_rows": 0}
    seen_prices: dict[str, float] = {}

    for r in range(2, ws.max_row + 1):
        if ws.cell(r, 1).value is None:
            continue
        date      = iso(ws.cell(r, 1).value)
        ticker    = str(ws.cell(r, 2).value).strip().upper()
        action    = str(ws.cell(r, 3).value).strip().upper()
        is_real   = 0 if str(ws.cell(r, 4).value).strip() == "Hypothetical" else 1
        conv      = ws.cell(r, 5).value
        reason    = (str(ws.cell(r, 6).value).strip() if ws.cell(r, 6).value else None)
        qty       = float(ws.cell(r, 7).value)
        price     = float(ws.cell(r, 8).value)
        sell_date = iso(ws.cell(r, 12).value)
        sell_qty  = ws.cell(r, 13).value
        sell_px   = ws.cell(r, 14).value

        thesis = VOCAB_MAP.get(reason) if reason else None
        forced = 0 if reason == "Wedding Funds" else 1

        cur.execute(
            """INSERT INTO decisions
               (decided_on, ticker, action, qty, price, conviction, thesis,
                thesis_raw, is_real, is_discretionary, source, source_row)
               VALUES (?,?,?,?,?,?,?,?,?,?, 'sheet_import', ?)""",
            (date, ticker, action, qty, price,
             int(conv) if conv is not None else None,
             thesis, reason, is_real, forced, r))
        report["decisions"] += 1

        # -- Fix #1: split the embedded sell out of a buy row ---------------
        if action == "BUY" and sell_px is not None and sell_qty is not None:
            cur.execute(
                """INSERT INTO decisions
                   (decided_on, ticker, action, qty, price, conviction, thesis,
                    thesis_raw, is_real, is_discretionary, source, source_row,
                    quality_flags, note)
                   VALUES (?,?,?,?,?,NULL,NULL,NULL,?,1,'sheet_import',?,
                           'SPLIT_FROM_BUY_ROW',
                           'Exit recorded in cols L-N of the buy row; sell-side conviction/thesis were never captured.')""",
                (sell_date or date, ticker, "SELL", float(sell_qty),
                 float(sell_px), is_real, r))
            report["decisions"] += 1
            report["split_rows"].append((r, ticker))

        # -- Fix #6: harvest the cached GOOGLEFINANCE fallback ---------------
        f = str(ws.cell(r, 9).value or "")
        m = GF_FALLBACK.search(f)
        if m and ticker not in seen_prices:
            seen_prices[ticker] = float(m.group(1))

    for tkr, px in seen_prices.items():
        cur.execute("INSERT OR IGNORE INTO prices (ticker, on_date, close) VALUES (?,?,?)",
                    (tkr, IMPORT_ASOF, px))
        report["price_rows"] += 1

    # -- Fix #3 & #5: proceeds links -----------------------------------------
    # EXTERNAL for wedding sells (confirmed by the reason text itself);
    # INFERRED same-day rotation when a discretionary sell shares a date
    # with >=1 buy; UNKNOWN->CASH placeholder otherwise, for review in the UI.
    sells = cur.execute(
        """SELECT id, decided_on, thesis_raw, is_discretionary FROM decisions
           WHERE action='SELL' AND is_real=1"""
    ).fetchall()
    inferred, unknown = 0, 0
    for s in sells:
        if s["is_discretionary"] == 0:
            cur.execute(
                """INSERT INTO proceeds_links
                   (sell_decision_id, destination_kind, confidence)
                   VALUES (?,'EXTERNAL','CONFIRMED')""", (s["id"],))
            continue
        buys = cur.execute(
            """SELECT id FROM decisions
               WHERE action='BUY' AND is_real=1 AND decided_on=? AND id != ?""",
            (s["decided_on"], s["id"])).fetchall()
        if buys:
            for b in buys:
                cur.execute(
                    """INSERT INTO proceeds_links
                       (sell_decision_id, destination_kind, dest_decision_id, confidence)
                       VALUES (?,'DECISION',?,'INFERRED')""", (s["id"], b["id"]))
                inferred += 1
        else:
            cur.execute(
                """INSERT INTO proceeds_links
                   (sell_decision_id, destination_kind, confidence)
                   VALUES (?,'CASH','UNKNOWN')""", (s["id"],))
            unknown += 1
    report["links_inferred"] = inferred
    report["links_unknown"] = unknown

    con.commit()
    print("MIGRATION COMPLETE")
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
