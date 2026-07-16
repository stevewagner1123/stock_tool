"""Phase 1 milestone check: does the database reproduce true realized P&L?

Prints:
  1. Realized return per closure (known-basis only) — compare to the audit.
  2. Orphan sells (baseline lots) — honest unknowns, not errors.
  3. Open positions implied by remaining lot quantities.
  4. Proceeds-link review queue (INFERRED + UNKNOWN rows for the Phase 2 UI).
  5. Headline stats computed the honest way: discretionary real closures only.
"""

from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from stocktool.db import connect
from stocktool.lotmatch import run_fifo


def main() -> None:
    con = connect()
    stats = run_fifo(con)

    print("FIFO:", {k: v for k, v in stats.items() if k != "orphan_sells"})

    print("\n== 1. REALIZED CLOSURES (known cost basis) ==")
    rows = con.execute("""
        SELECT d.decided_on AS sold_on, d.ticker, c.qty, l.cost_basis,
               c.sell_price,
               (c.sell_price - l.cost_basis) / l.cost_basis AS ret,
               (c.sell_price - l.cost_basis) * c.qty        AS pnl,
               l.opened_on,
               CAST(julianday(d.decided_on) - julianday(l.opened_on) AS INT) AS days,
               d.is_discretionary AS disc
        FROM closures c
        JOIN lots l      ON l.id = c.lot_id
        JOIN decisions d ON d.id = c.sell_decision_id
        WHERE l.cost_basis IS NOT NULL
        ORDER BY d.decided_on""").fetchall()
    tot = 0.0
    for r in rows:
        tot += r["pnl"]
        tag = "" if r["disc"] else "  [FORCED]"
        print(f"  {r['sold_on']}  {r['ticker']:6s} {r['qty']:8.2f} sh"
              f"  {r['cost_basis']:8.2f} -> {r['sell_price']:8.2f}"
              f"  {r['ret']*100:+7.1f}%  ${r['pnl']:+9.2f}  {r['days']:4d}d{tag}")
    print(f"  TOTAL realized P&L (known basis): ${tot:+.2f} across {len(rows)} closures")

    print("\n== 2. ORPHAN SELLS (position pre-dates the record; basis unknown) ==")
    for r in con.execute("""
        SELECT d.decided_on, d.ticker, c.qty, c.sell_price
        FROM closures c JOIN lots l ON l.id=c.lot_id
        JOIN decisions d ON d.id=c.sell_decision_id
        WHERE l.is_baseline=1 ORDER BY d.decided_on"""):
        print(f"  {r['decided_on']}  {r['ticker']:6s} {r['qty']:8.2f} sh sold @ {r['sell_price']:.2f}")

    print("\n== 3. OPEN POSITIONS (remaining lot qty > 0) ==")
    for r in con.execute("""
        SELECT ticker, SUM(remaining_qty) q,
               SUM(remaining_qty*cost_basis)/SUM(remaining_qty) avg_basis
        FROM lots WHERE remaining_qty > 1e-9 AND is_baseline=0
        GROUP BY ticker ORDER BY ticker"""):
        print(f"  {r['ticker']:6s} {r['q']:9.3f} sh  avg basis {r['avg_basis']:.2f}")

    print("\n== 4. PROCEEDS LINKS NEEDING REVIEW ==")
    for r in con.execute("""
        SELECT p.confidence, s.decided_on, s.ticker AS sold,
               COALESCE(b.ticker, p.destination_kind) AS went_to
        FROM proceeds_links p
        JOIN decisions s ON s.id = p.sell_decision_id
        LEFT JOIN decisions b ON b.id = p.dest_decision_id
        WHERE p.confidence != 'CONFIRMED'
        ORDER BY s.decided_on"""):
        print(f"  [{r['confidence']:8s}] {r['decided_on']}  sold {r['sold']:6s} -> {r['went_to']}")

    print("\n== 5. HONEST HEADLINE (discretionary, real, known-basis closures) ==")
    r = con.execute("""
        SELECT COUNT(*) n,
               SUM(CASE WHEN c.sell_price > l.cost_basis THEN 1 ELSE 0 END) wins,
               SUM((c.sell_price - l.cost_basis) * c.qty) pnl
        FROM closures c
        JOIN lots l ON l.id=c.lot_id
        JOIN decisions d ON d.id=c.sell_decision_id
        WHERE l.cost_basis IS NOT NULL AND d.is_discretionary=1 AND d.is_real=1
    """).fetchone()
    print(f"  closures: {r['n']}   wins: {r['wins']}   "
          f"hit rate: {r['wins']/r['n']*100:.0f}%   realized P&L: ${r['pnl']:+.2f}")
    print("  (Old sheet said 44.6% win rate on -$504 'decision cost' — computed on the wrong prices.)")


if __name__ == "__main__":
    main()
