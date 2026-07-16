"""Return math from first principles — the Phase 3 textbook chapter.

Everything here is a pure function: numbers in, numbers out. No database,
no network. That's what makes this file 100% provable in tests.

LESSON 1 — SIMPLE vs LOG RETURNS (why there are two)
----------------------------------------------------
  simple: r = P1/P0 - 1          log: r = ln(P1/P0)

* SIMPLE returns add ACROSS A PORTFOLIO: a 50/50 mix of +10% and -10%
  really is 0%. Log returns don't do this.
* LOG returns add ACROSS TIME: +10% then -10% is ln(1.1)+ln(0.9),
  exactly. Simple returns don't: (1.1)(0.9)-1 = -1% — "volatility drag".
* The trap they expose: -50% then +50% is NOT breakeven, it's -25%.
Rule: aggregate positions with simple, aggregate time by compounding
(or summing logs), and never arithmetic-average simple returns over time.

LESSON 2 — TIME-WEIGHTED RETURN (TWR)
-------------------------------------
Answers: "How good were the PICKS, ignoring when I added/removed money?"
It's the only number that's fair to compare to SPY, and what fund managers
must report (GIPS) precisely because they don't control client deposits.
Method: chop time at every external cash flow, compute each sub-period's
return with the flow removed, compound. Daily granularity automates it:
with flows F_t arriving at the START of day t,

    r_t = V_t / (V_{t-1} + F_t) - 1        TWR = prod(1+r_t) - 1

LESSON 3 — MONEY-WEIGHTED RETURN (IRR / XIRR)
---------------------------------------------
Answers: "What did MY dollars earn, given WHEN I moved them?" It's the
discount rate making all dated cash flows net to zero. No closed form —
solved numerically (we bisect). Diagnosis the pair enables: TWR > MWR
means the picks were fine but your money arrived at bad times.

LESSON 4 — DRAWDOWN, SHARPE, SORTINO
------------------------------------
Max drawdown: worst peak-to-trough drop — the pain metric.
Sharpe: mean excess return / stdev, annualized. FAILURE MODE at this
ledger's size: the standard error of an estimated Sharpe is roughly
sqrt((1 + SR^2/2) / n) per sqrt(year-fraction) — with a year of daily
data even SR=1.0 carries an error bar of ~±0.08 daily-SE units, and with
few observations the estimate is mostly noise. We therefore return the
SE alongside the ratio; the UI must show both or show neither.
Sortino: like Sharpe but only downside deviation in the denominator —
doesn't punish upside volatility (which nobody complains about).
"""

from __future__ import annotations
import math
from datetime import date


def simple_return(p0: float, p1: float) -> float:
    return p1 / p0 - 1.0


def log_return(p0: float, p1: float) -> float:
    return math.log(p1 / p0)


def compound(simple_returns: list[float]) -> float:
    """Link per-period simple returns into one total return.
    (Equivalent to summing log returns then exponentiating.)"""
    total = 1.0
    for r in simple_returns:
        total *= (1.0 + r)
    return total - 1.0


def annualize(total_return: float, days: int) -> float | None:
    """Geometric annualization. Refuses windows under 30 days: turning a
    two-week +5% into '+250%/yr' is arithmetic fiction, not information."""
    if days < 30:
        return None
    return (1.0 + total_return) ** (365.0 / days) - 1.0


# ---------------------------------------------------------------------------
# Time-weighted return
# ---------------------------------------------------------------------------

def twr_daily(values: list[float], flows: list[float],
              flows_at: str = "start") -> list[float]:
    """Per-day simple returns with external flows stripped out.

    values[t] = portfolio market value at END of day t
    flows[t]  = net external flow DURING day t (contributions positive,
                withdrawals negative)

    THE CONVENTION CHOICE (a real bug this code once had):
      flows_at="start"  r = V_t / (V_{t-1} + F_t) - 1
        Right for DEPOSITS: cash that arrived before the day's move and
        participated in it.
      flows_at="end"    r = (V_t - F_t) / V_{t-1} - 1
        Right for TRADES: our flows are executions at intraday prices, so
        a sale's proceeds already CONTAIN the day's gain. Start-of-day
        convention would subtract that gain out of the return before
        measuring it — silently understating performance on every
        rotation day. (Industry splits the difference with Modified
        Dietz; at daily granularity picking the honest end is enough.)

    Days with zero capital at risk contribute r=0 — 'no money invested'
    is not a return of any kind.
    """
    if len(values) != len(flows):
        raise ValueError("values and flows must align")
    if flows_at not in ("start", "end"):
        raise ValueError("flows_at must be 'start' or 'end'")
    rets: list[float] = []
    for t in range(1, len(values)):
        if flows_at == "start":
            base, top = values[t - 1] + flows[t], values[t]
        else:
            base, top = values[t - 1], values[t] - flows[t]
        rets.append(top / base - 1.0 if abs(base) > 1e-9 else 0.0)
    return rets


def growth_curve(daily_returns: list[float]) -> list[float]:
    """Growth of $1. The honest 'me vs SPY' chart: both lines start at the
    same dollar and neither is polluted by the size/timing of deposits."""
    out, g = [1.0], 1.0
    for r in daily_returns:
        g *= (1.0 + r)
        out.append(g)
    return out


# ---------------------------------------------------------------------------
# Money-weighted return
# ---------------------------------------------------------------------------

def xirr(cashflows: list[tuple[date, float]]) -> float | None:
    """Annualized IRR of dated flows (money in = negative, money out /
    ending value = positive).

    Solved by BISECTION on NPV(rate): slower than Newton's method but it
    cannot diverge or oscillate — the right trade for a tool that must
    never hang or lie. Returns None when IRR is undefined (all flows the
    same sign) rather than inventing a number.
    """
    if len(cashflows) < 2:
        return None
    t0 = min(d for d, _ in cashflows)

    def npv(rate: float) -> float:
        return sum(cf / (1.0 + rate) ** ((d - t0).days / 365.0)
                   for d, cf in cashflows)

    lo, hi = -0.999, 10.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2.0
        f_mid = npv(mid)
        if abs(f_mid) < 1e-9:
            return mid
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# Risk metrics
# ---------------------------------------------------------------------------

def max_drawdown(curve: list[float]) -> float:
    """Most negative peak-to-trough decline of a value curve (<= 0)."""
    peak, worst = float("-inf"), 0.0
    for v in curve:
        peak = max(peak, v)
        if peak > 0:
            worst = min(worst, v / peak - 1.0)
    return worst


def _mean_std(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    return m, math.sqrt(var)


def sharpe(daily_returns: list[float], periods_per_year: int = 252,
           rf_annual: float = 0.0) -> dict | None:
    """Annualized Sharpe WITH its standard error (Lo 2002 approximation),
    because at this ledger's size the error bar IS the headline.
    Returns None below n=20 — refusing to answer beats answering badly."""
    n = len(daily_returns)
    if n < 20:
        return None
    rf_daily = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0
    m, s = _mean_std([r - rf_daily for r in daily_returns])
    if s == 0:
        return None
    sr_daily = m / s
    sr = sr_daily * math.sqrt(periods_per_year)
    se = math.sqrt((1.0 + sr_daily ** 2 / 2.0) / n) * math.sqrt(periods_per_year)
    return {"sharpe": sr, "se": se, "n": n}


def sortino(daily_returns: list[float], periods_per_year: int = 252) -> float | None:
    n = len(daily_returns)
    if n < 20:
        return None
    m = sum(daily_returns) / n
    dd = math.sqrt(sum(min(r, 0.0) ** 2 for r in daily_returns) / n)
    if dd == 0:
        return None
    return m / dd * math.sqrt(periods_per_year)
