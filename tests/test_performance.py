"""Performance & counterfactual tests (built in Phase 3) — every formula
proven against numbers you can verify by
hand. This is the deeper pytest lesson: DESIGN test data so the correct
answer is obvious, then the test documents the math as well as guarding it.
"""

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from stocktool import returns as R
from stocktool import counterfactual as CF

SCHEMA = (Path(__file__).parent.parent / "stocktool" / "schema.sql").read_text()


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript(SCHEMA)
    yield c
    c.close()


# ------------------------------------------------------------- returns --

def test_simple_vs_log_the_classic_trap():
    # -50% then +50% is NOT breakeven
    assert R.compound([-0.5, 0.5]) == pytest.approx(-0.25)
    # log returns add across time exactly
    assert R.log_return(100, 50) + R.log_return(50, 75) \
        == pytest.approx(R.log_return(100, 75))


def test_twr_ignores_deposit_timing():
    """Day 1: $100 grows to $110 (+10%). Day 2: deposit $890 at open
    (bad timing!), market drops 10%: (110+890)*0.9 = 900.
    Money-weighted view: lost $80 overall. Time-weighted: (1.1)(0.9)-1
    = -1% — the PICKS lost 1%, the deposit timing lost the rest."""
    values = [100.0, 110.0, 900.0]
    flows = [0.0, 0.0, 890.0]
    daily = R.twr_daily(values, flows)
    assert daily == [pytest.approx(0.10), pytest.approx(-0.10)]
    assert R.compound(daily) == pytest.approx(-0.01)


def test_twr_empty_days_are_zero_not_crash():
    assert R.twr_daily([0.0, 0.0, 100.0, 105.0],
                       [0.0, 0.0, 100.0, 0.0]) \
        == [0.0, 0.0, pytest.approx(0.05)]


def test_xirr_doubles_in_a_year():
    flows = [(date(2025, 1, 1), -100.0), (date(2026, 1, 1), 200.0)]
    assert R.xirr(flows) == pytest.approx(1.0, abs=1e-4)   # +100%/yr


def test_xirr_undefined_when_all_same_sign():
    assert R.xirr([(date(2025, 1, 1), -100.0),
                   (date(2026, 1, 1), -50.0)]) is None


def test_max_drawdown():
    # 100 -> 120 -> 60 -> 90: worst is 60/120 - 1 = -50%
    assert R.max_drawdown([100, 120, 60, 90]) == pytest.approx(-0.5)


def test_annualize_refuses_short_windows():
    assert R.annualize(0.05, 14) is None
    assert R.annualize(0.10, 365) == pytest.approx(0.10)


def test_sharpe_reports_its_own_uncertainty():
    rets = [0.001, -0.002, 0.003, 0.0, 0.002] * 20   # n=100
    s = R.sharpe(rets)
    assert s is not None and s["n"] == 100 and s["se"] > 0
    assert R.sharpe(rets[:5]) is None                 # refuses tiny n


# ------------------------------------------------- counterfactual seed --

def _seed(con):
    """Hand-computable world:
    2026-01-02  buy 10 QS @ 5.00   (SPY adj 100)
    2026-03-02  sell 10 QS @ 6.00  (SPY adj 105, QS adj 6.00)
                -> my ret +20%, SPY +5%, alpha +15%
                confirmed rotation: proceeds -> NVDA @ 100
    asof 2026-06-01: QS adj 6.60 (+10% since sell),
                     NVDA adj 120 (+20% since rotation), SPY 110.25 (+5%)
    """
    con.executescript("""
    INSERT INTO decisions (id,decided_on,ticker,action,qty,price) VALUES
      (1,'2026-01-02','QS','BUY',10,5.0),
      (2,'2026-03-02','QS','SELL',10,6.0),
      (3,'2026-03-02','NVDA','BUY',6,100.0);
    INSERT INTO lots (id,buy_decision_id,ticker,opened_on,qty,cost_basis,
                      remaining_qty,is_baseline)
      VALUES (1,1,'QS','2026-01-02',10,5.0,0,0),
             (2,3,'NVDA','2026-03-02',6,100.0,6,0);
    INSERT INTO closures (lot_id,sell_decision_id,qty,sell_price)
      VALUES (1,2,10,6.0);
    INSERT INTO proceeds_links
      (sell_decision_id,destination_kind,dest_decision_id,confidence)
      VALUES (2,'DECISION',3,'CONFIRMED');
    INSERT INTO prices (ticker,on_date,close,adj_close) VALUES
      ('SPY','2026-01-02',100,100),('SPY','2026-03-02',105,105),
      ('SPY','2026-06-01',110.25,110.25),
      ('QS','2026-01-02',5,5),('QS','2026-03-02',6,6),
      ('QS','2026-04-01',6.3,6.3),('QS','2026-05-29',6.45,6.45),
      ('QS','2026-06-01',6.6,6.6),
      ('NVDA','2026-03-02',100,100),('NVDA','2026-06-01',120,120);
    """)
    con.commit()


def test_px_uses_prior_trading_day_never_future(con):
    _seed(con)
    # Jan 3 has no QS row -> falls back to Jan 2's price
    assert CF.px(con, "QS", "2026-01-03") == pytest.approx(5.0)
    # Jan 1 has nothing before it within tolerance -> None, not next-day peek
    assert CF.px(con, "QS", "2026-01-01") is None


def test_buy_grading_alpha(con):
    _seed(con)
    g = CF.grade_closures(con)
    assert g["skipped_no_spy"] == 0
    row = g["rows"][0]
    assert row["ret"] == pytest.approx(0.20)
    assert row["spy_ret"] == pytest.approx(0.05)
    assert row["alpha"] == pytest.approx(0.15)


def test_sell_three_grades(con):
    _seed(con)
    g = CF.grade_sells(con)
    row = [r for r in g["rows"] if r["ticker"] == "QS"][0]
    # QS +10% since sell -> holding would have won -> vs_hold = -10%
    assert row["vs_hold"] == pytest.approx(-0.10)
    # SPY +5% vs QS +10% since sell -> rotating to SPY loses 5pp
    assert row["vs_spy"] == pytest.approx(-0.05)
    # 30d timing grade: QS 6.00 -> 6.30 = +5% (asof covers the window)
    assert row["move_30d"] == pytest.approx(0.05)
    # 90d window ends 2026-05-31; nearest prior px within tolerance is
    # 2026-05-29 @ 6.45 -> +7.5%. (Without that row the engine correctly
    # returns None rather than stretch a stale price — that refusal was
    # this test's first failure, and the engine was right.)
    assert row["move_90d"] == pytest.approx(0.075)


def test_rotation_scorecard_confirmed_only(con):
    _seed(con)
    rc = CF.rotation_scorecard(con)
    assert rc["pending_links"] == 0
    row = rc["rows"][0]
    # NVDA +20% vs staying in QS +10% -> rotation alpha +10pp
    assert row["dest_ret"] == pytest.approx(0.20)
    assert row["stay_ret"] == pytest.approx(0.10)
    assert row["rotation_alpha"] == pytest.approx(0.10)
    # demote the link -> it must vanish from the scorecard
    con.execute("UPDATE proceeds_links SET confidence='INFERRED'")
    rc2 = CF.rotation_scorecard(con)
    assert rc2["rows"] == [] and rc2["pending_links"] == 1


def test_conviction_calibration_counts_n(con):
    rows = [
        {"conviction": 3, "alpha": 0.10, "forced": False},
        {"conviction": 3, "alpha": -0.02, "forced": False},
        {"conviction": 5, "alpha": 0.30, "forced": False},
        {"conviction": 5, "alpha": 0.99, "forced": True},   # excluded
        {"conviction": None, "alpha": 0.50, "forced": False},  # excluded
    ]
    cal = CF.conviction_calibration(rows)
    assert cal == [
        {"conviction": 3, "n": 2, "mean_alpha": pytest.approx(0.04)},
        {"conviction": 5, "n": 1, "mean_alpha": pytest.approx(0.30)},
    ]


def test_portfolio_series_twr_matches_hand_math(con):
    _seed(con)
    ps = CF.portfolio_series(con)
    assert ps["excluded"] == []
    daily = R.twr_daily(ps["values"], ps["flows"], flows_at="end")
    twr = R.compound(daily)
    # Hand math: QS leg 5.00->6.00 on $50 (+20%), then NVDA leg
    # 100->120 on $600 (+20%). Sub-period returns compound:
    # 1.20 * 1.20 - 1 = +44%. The flows on rotation day (-$60 sale,
    # +$600 buy) are TRADES at intraday prices, so flows_at="end" —
    # with flows_at="start" the sale's embedded +20% gain gets stripped
    # before measurement and TWR wrongly reads +22% (the bug we caught).
    assert twr == pytest.approx(0.44, abs=1e-9)
    # sanity: flows sum = contributions - withdrawals = 50 - 60 + 600
    assert sum(ps["flows"]) == pytest.approx(590.0)


def test_spy_curve_aligned_to_same_calendar(con):
    _seed(con)
    ps = CF.portfolio_series(con)
    spy = CF.spy_daily_returns(con, ps["dates"])
    assert len(spy) == len(ps["dates"]) - 1
    assert R.compound(spy) == pytest.approx(0.1025)   # 100 -> 110.25


def test_flow_convention_matters(con):
    """The bug, preserved as a lesson: same data, two conventions,
    materially different answers. Deposits -> 'start'; trades -> 'end'."""
    _seed(con)
    ps = CF.portfolio_series(con)
    end = R.compound(R.twr_daily(ps["values"], ps["flows"], flows_at="end"))
    start = R.compound(R.twr_daily(ps["values"], ps["flows"], flows_at="start"))
    assert end == pytest.approx(0.44, abs=1e-9)
    assert start < end          # start-of-day strips the rotation-day gain
