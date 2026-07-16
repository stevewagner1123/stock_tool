"""Phase 6 data layer + paper journal, proven on synthetic data.

Same doctrine as test_ledger.py: every test gets a fresh in-memory DB,
nothing touches the network (the functions under test are cache-only by
design — the two refresh_* functions are the ONLY network code and they
aren't exercised here), and every expected number is computable by hand
from the seeded rows.
"""

import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from stocktool import optionsdata as OD
from stocktool import options_journal as OJ

SCHEMA = (Path(__file__).parent.parent / "stocktool" / "schema.sql").read_text()


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript(SCHEMA)
    yield c
    c.close()


def _seed_prices(con, ticker, closes, start="2026-06-01"):
    """Consecutive daily closes (calendar days — gaps don't matter to RV,
    which counts rows, not days)."""
    d = date.fromisoformat(start)
    for i, px in enumerate(closes):
        con.execute(
            "INSERT OR REPLACE INTO prices (ticker,on_date,close,adj_close)"
            " VALUES (?,?,?,?)",
            (ticker, (d + timedelta(days=i)).isoformat(), px, px))
    con.commit()
    return (d + timedelta(days=len(closes) - 1)).isoformat()  # last date


def _chain_row(con, ticker, on_date, expiry, strike, opt_type, *,
               bid=1.0, ask=1.2, last=1.1, iv=0.5, oi=100, vol=10,
               spot=100.0):
    con.execute(
        """INSERT OR REPLACE INTO option_chains
           (ticker,on_date,expiry,strike,opt_type,bid,ask,last,implied_vol,
            open_interest,volume,spot) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (ticker, on_date, expiry, strike, opt_type, bid, ask, last, iv,
         oi, vol, spot))
    con.commit()


def _dte(on_date, days):
    return (date.fromisoformat(on_date) + timedelta(days=days)).isoformat()


# ------------------------------------------------- realized vol ----------

def test_realized_vol_hand_computed(con):
    """Alternating +1%/-1% log returns: mean 0, sample variance
    a^2 * n/(n-1), so rv = a * sqrt(n/(n-1)) * sqrt(252) — an envelope
    calculation, which is the point."""
    a = 0.01
    closes, px = [100.0], 100.0
    for i in range(30):                      # 30 returns, alternating sign
        px *= math.exp(a if i % 2 == 0 else -a)
        closes.append(px)
    last = _seed_prices(con, "XYZ", closes)
    rv = OD.realized_vol(con, "XYZ", window=30, asof=last)
    expected = a * math.sqrt(30 / 29) * math.sqrt(252)
    assert rv == pytest.approx(expected, rel=1e-12)


def test_realized_vol_refuses_thin_history(con):
    """11 closes cannot support an RV30 — None, not a guess."""
    last = _seed_prices(con, "XYZ", [100 + i for i in range(11)])
    assert OD.realized_vol(con, "XYZ", window=30, asof=last) is None
    # and nothing was cached for the refusal
    n = con.execute("SELECT COUNT(*) c FROM realized_vol_cache").fetchone()
    assert n["c"] == 0


def test_realized_vol_uses_cache_on_second_call(con):
    closes = [100.0 * math.exp(0.005 * i) for i in range(25)]
    last = _seed_prices(con, "XYZ", closes)
    rv1 = OD.realized_vol(con, "XYZ", window=20, asof=last)
    # sabotage the underlying prices; a cache hit won't notice
    con.execute("DELETE FROM prices")
    con.commit()
    assert OD.realized_vol(con, "XYZ", window=20, asof=last) == rv1


# ------------------------------------------------- quote quality ---------

def test_junk_quotes_excluded_and_counted(con):
    d = "2026-07-01"
    e = _dte(d, 30)
    # good ATM pair
    _chain_row(con, "XYZ", d, e, 100.0, "CALL", iv=0.50)
    _chain_row(con, "XYZ", d, e, 100.0, "PUT", iv=0.54)
    # junk: no IV / absurd IV / no bid and never traded
    _chain_row(con, "XYZ", d, e, 105.0, "CALL", iv=None)
    _chain_row(con, "XYZ", d, e, 110.0, "CALL", iv=9.0)
    _chain_row(con, "XYZ", d, e, 115.0, "CALL", iv=0.6, bid=0.0, last=0.0,
               vol=0)
    ts = OD.term_structure(con, "XYZ", d)
    assert len(ts["points"]) == 1
    pt = ts["points"][0]
    assert pt["atm_iv"] == pytest.approx(0.52)      # (0.50+0.54)/2
    assert pt["sides_used"] == ["CALL", "PUT"]
    assert ts["excluded_quotes"] == {"no_iv": 1, "iv_out_of_range": 1,
                                     "no_bid_no_trade": 1}


def test_expiry_with_no_usable_quotes_is_excluded(con):
    d = "2026-07-01"
    _chain_row(con, "XYZ", d, _dte(d, 10), 100.0, "CALL", iv=0.5)
    _chain_row(con, "XYZ", d, _dte(d, 40), 100.0, "CALL", iv=None)  # junk
    ts = OD.term_structure(con, "XYZ", d)
    assert [p["dte"] for p in ts["points"]] == [10]
    assert ts["excluded_expiries"] == 1


def test_atm_picks_nearest_strike_to_spot(con):
    d = "2026-07-01"
    e = _dte(d, 25)
    for k, iv in ((90.0, 0.70), (99.0, 0.50), (120.0, 0.80)):
        _chain_row(con, "XYZ", d, e, k, "CALL", iv=iv, spot=100.0)
    ts = OD.term_structure(con, "XYZ", d)
    pt = ts["points"][0]
    assert pt["strikes_used"] == [99.0]
    assert pt["atm_iv"] == pytest.approx(0.50)
    assert pt["sides_used"] == ["CALL"]             # no usable put existed


# ------------------------------------------------- term structure --------

def test_interpolate_iv_in_total_variance(con):
    """Hand check: var(20d)=.5^2*20=5, var(40d)=.4^2*40=6.4; linear at 30
    gives 5.7, so iv30 = sqrt(5.7/30) = 0.435889..."""
    pts = [{"dte": 20, "atm_iv": 0.5}, {"dte": 40, "atm_iv": 0.4}]
    assert OD.interpolate_iv(pts, 30) == pytest.approx(
        math.sqrt(5.7 / 30), rel=1e-12)
    # exact node needs no interpolation
    assert OD.interpolate_iv(pts, 20) == 0.5
    # no bracket -> refuse, never extrapolate
    assert OD.interpolate_iv(pts, 10) is None
    assert OD.interpolate_iv(pts, 60) is None
    assert OD.interpolate_iv([], 30) is None


def test_term_slope_detects_inversion(con):
    inv = OD.term_slope([{"dte": 7, "atm_iv": 0.80},
                         {"dte": 45, "atm_iv": 0.50}])
    assert inv["inverted"] is True
    assert inv["slope_per_day"] == pytest.approx((0.50 - 0.80) / 38)
    flat = OD.term_slope([{"dte": 7, "atm_iv": 0.40},
                          {"dte": 45, "atm_iv": 0.45}])
    assert flat["inverted"] is False
    assert OD.term_slope([{"dte": 7, "atm_iv": 0.8}]) is None  # one point


def test_straddle_price_needs_both_legs_at_one_strike(con):
    d = "2026-07-01"
    e = _dte(d, 14)
    _chain_row(con, "XYZ", d, e, 100.0, "CALL", bid=3.0, ask=3.4)
    _chain_row(con, "XYZ", d, e, 100.0, "PUT", bid=2.8, ask=3.0)
    _chain_row(con, "XYZ", d, e, 105.0, "CALL", bid=1.0, ask=1.2)  # lone leg
    s = OD.atm_straddle_price(con, "XYZ", e, d)
    assert s["strike"] == 100.0
    assert s["price"] == pytest.approx(3.2 + 2.9)   # sum of mids
    # kill the put's quote quality -> no complete straddle anywhere
    con.execute("""UPDATE option_chains SET bid=0, last=0, volume=0
                   WHERE opt_type='PUT'""")
    con.commit()
    assert OD.atm_straddle_price(con, "XYZ", e, d) is None


# ------------------------------------------------- earnings --------------

def test_next_earnings_day_count(con):
    con.execute("""INSERT INTO earnings_dates VALUES ('XYZ','2026-07-20',
                   '2026-07-01')""")
    con.commit()
    ne = OD.next_earnings(con, "XYZ", "2026-07-05")
    assert ne == {"on_date": "2026-07-20", "days": 15}
    assert OD.next_earnings(con, "XYZ", "2026-07-21") is None


def test_post_earnings_moves_bracket_the_date(con):
    # trading days 1,2,3... earnings on the 4th (a non-trading day is fine:
    # the window brackets it either way)
    _seed_prices(con, "XYZ", [100.0, 101.0, 102.0, 110.0, 111.0],
                 start="2026-06-01")
    con.execute("""INSERT INTO earnings_dates VALUES ('XYZ','2026-06-04',
                   '2026-06-30')""")
    con.commit()
    out = OD.post_earnings_moves(con, "XYZ", asof="2026-07-01")
    assert len(out["rows"]) == 1
    r = out["rows"][0]
    # last close BEFORE 06-04 is 102 (06-03); first AFTER is 111 (06-05)
    assert r["from"] == "2026-06-03" and r["to"] == "2026-06-05"
    assert r["move"] == pytest.approx(111.0 / 102.0 - 1.0)


def test_post_earnings_moves_exclusions_counted(con):
    _seed_prices(con, "XYZ", [100.0, 101.0], start="2026-06-01")
    con.executemany("INSERT INTO earnings_dates VALUES ('XYZ',?,?)", [
        ("2026-03-01", "2026-06-30"),   # no prices anywhere near it
        ("2026-06-01", "2026-06-30"),   # nothing strictly before it
    ])
    con.commit()
    out = OD.post_earnings_moves(con, "XYZ", asof="2026-07-01")
    assert out["rows"] == []
    assert out["excluded"]["no_price_coverage"] == 2


def test_cache_gap_pairs_excluded(con):
    con.executemany(
        "INSERT INTO prices (ticker,on_date,close,adj_close) VALUES "
        "('XYZ',?,?,?)",
        [("2026-05-01", 100.0, 100.0), ("2026-06-01", 130.0, 130.0)])
    con.execute("""INSERT INTO earnings_dates VALUES ('XYZ','2026-05-15',
                   '2026-06-30')""")
    con.commit()
    out = OD.post_earnings_moves(con, "XYZ", asof="2026-07-01")
    assert out["rows"] == []
    assert out["excluded"]["cache_gap"] == 1


# ------------------------------------------------- the journal -----------

def _legs_straddle(expiry, strike=100.0):
    return [
        {"opt_type": "CALL", "side": "SHORT", "qty": 1, "strike": strike,
         "expiry": expiry, "entry_price": 3.2},
        {"opt_type": "PUT", "side": "SHORT", "qty": 1, "strike": strike,
         "expiry": expiry, "entry_price": 2.9},
    ]


def test_leg_geometry_enforced(con):
    e1, e2 = "2026-08-21", "2026-09-18"
    # a "straddle" of two calls is a mislabel, not a straddle
    with pytest.raises(ValueError, match="STRADDLE"):
        OJ.open_paper_trade(con, ticker="XYZ", strategy="STRADDLE",
                            legs=[
                                {"opt_type": "CALL", "side": "SHORT",
                                 "qty": 1, "strike": 100.0, "expiry": e1},
                                {"opt_type": "CALL", "side": "SHORT",
                                 "qty": 1, "strike": 100.0, "expiry": e1},
                            ], open_cost=-500.0)
    # a calendar with one expiry has no time axis
    with pytest.raises(ValueError, match="CALENDAR"):
        OJ.open_paper_trade(con, ticker="XYZ", strategy="CALENDAR",
                            legs=[
                                {"opt_type": "CALL", "side": "SHORT",
                                 "qty": 1, "strike": 100.0, "expiry": e1},
                                {"opt_type": "CALL", "side": "LONG",
                                 "qty": 1, "strike": 100.0, "expiry": e1},
                            ], open_cost=100.0)
    # garbage leg fields named in the error
    with pytest.raises(ValueError, match="leg 1"):
        OJ.open_paper_trade(con, ticker="XYZ", strategy="SINGLE_LEG",
                            legs=[{"opt_type": "CALL", "side": "LONG",
                                   "qty": 0, "strike": 100.0,
                                   "expiry": e1}], open_cost=100.0)
    assert con.execute(
        "SELECT COUNT(*) c FROM option_paper_trades").fetchone()["c"] == 0


def test_open_writes_legs_and_vol_snapshot(con):
    """Invariant 2 end to end: chain + prices seeded -> the OPEN snapshot
    lands with a real iv30/rv30, all from cache, zero network."""
    d = "2026-07-01"
    # 31 flat-ish closes so rv30 exists; expiries at 20/40d so iv30
    # interpolates: var = .5^2*20=5 and .4^2*40=6.4 -> iv30 = sqrt(5.7/30)
    closes = [100.0 * math.exp(0.002 * i) for i in range(31)]
    _seed_prices(con, "XYZ", closes, start="2026-06-01")
    for dte, iv in ((20, 0.5), (40, 0.4)):
        e = _dte(d, dte)
        _chain_row(con, "XYZ", d, e, 100.0, "CALL", iv=iv)
        _chain_row(con, "XYZ", d, e, 100.0, "PUT", iv=iv)
    con.execute("INSERT INTO earnings_dates VALUES ('XYZ','2026-07-15',?)",
                (d,))
    con.commit()

    tid = OJ.open_paper_trade(
        con, ticker="xyz", strategy="STRADDLE",
        legs=_legs_straddle("2026-07-21"), open_cost=-610.0,
        thesis="Earnings IV", conviction=4, opened_on=d)

    legs = con.execute("SELECT * FROM option_legs WHERE trade_id=?",
                       (tid,)).fetchall()
    assert [l["opt_type"] for l in legs] == ["CALL", "PUT"]
    snap = con.execute(
        """SELECT * FROM option_vol_snapshots
           WHERE trade_id=? AND taken_at='OPEN'""", (tid,)).fetchone()
    assert snap["iv30"] == pytest.approx(math.sqrt(5.7 / 30), rel=1e-9)
    assert snap["rv30"] is not None
    assert snap["days_to_earnings"] == 14
    # thesis joined the shared vocabulary
    v = con.execute("SELECT thesis FROM vocab").fetchall()
    assert "Earnings IV" in {r["thesis"] for r in v}


def test_close_grades_pnl_and_iv_crush(con):
    """The two-grade scorecard: P&L from the sign convention, crush from
    the OPEN vs CLOSE snapshots (a newer, lower-IV chain lands between)."""
    d_open, d_close = "2026-07-01", "2026-07-10"
    for dte, iv in ((20, 0.5), (40, 0.4)):
        e = _dte(d_open, dte)
        _chain_row(con, "XYZ", d_open, e, 100.0, "CALL", iv=iv)
        _chain_row(con, "XYZ", d_open, e, 100.0, "PUT", iv=iv)
    # short straddle: collected $610 -> open_cost = -610
    tid = OJ.open_paper_trade(con, ticker="XYZ", strategy="STRADDLE",
                              legs=_legs_straddle("2026-07-21"),
                              open_cost=-610.0, opened_on=d_open)
    # IV crushed: fresh chain snapshot at much lower vol
    for dte, iv in ((11, 0.30), (31, 0.28)):
        e = _dte(d_close, dte)
        _chain_row(con, "XYZ", d_close, e, 100.0, "CALL", iv=iv)
        _chain_row(con, "XYZ", d_close, e, 100.0, "PUT", iv=iv)
    # paid $270 to buy the straddle back -> close_value = -270
    OJ.close_paper_trade(con, tid, close_value=-270.0, closed_on=d_close)

    g = OJ.grade_trades(con)
    assert g["n_open"] == 0 and g["missing_crush"] == 0
    row = g["rows"][0]
    assert row["pnl"] == pytest.approx(-270.0 - (-610.0))   # +340: a win
    iv30_open = math.sqrt((0.25 * 20 + ((0.16 * 40 - 0.25 * 20) / 20) * 10)
                          / 30)
    assert row["iv30_open"] == pytest.approx(iv30_open, rel=1e-9)
    assert row["iv_crush"] == pytest.approx(row["iv30_open"]
                                            - row["iv30_close"])
    assert row["iv_crush"] > 0                               # it fired
    assert row["days_held"] == 9


def test_crush_missing_is_counted_not_faked(con):
    """No chain data at all: the trade still grades on P&L, the crush is
    None, and the miss is counted."""
    tid = OJ.open_paper_trade(con, ticker="XYZ", strategy="SINGLE_LEG",
                              legs=[{"opt_type": "CALL", "side": "LONG",
                                     "qty": 2, "strike": 105.0,
                                     "expiry": "2026-08-21",
                                     "entry_price": 4.0}],
                              open_cost=800.0, opened_on="2026-07-01")
    OJ.close_paper_trade(con, tid, close_value=920.0, closed_on="2026-07-08")
    g = OJ.grade_trades(con)
    assert g["missing_crush"] == 1
    assert g["rows"][0]["pnl"] == pytest.approx(120.0)
    assert g["rows"][0]["iv_crush"] is None


def test_close_is_single_shot_and_ordered(con):
    tid = OJ.open_paper_trade(con, ticker="XYZ", strategy="SINGLE_LEG",
                              legs=[{"opt_type": "PUT", "side": "LONG",
                                     "qty": 1, "strike": 95.0,
                                     "expiry": "2026-08-21"}],
                              open_cost=300.0, opened_on="2026-07-01")
    with pytest.raises(ValueError, match="precedes"):
        OJ.close_paper_trade(con, tid, close_value=100.0,
                             closed_on="2026-06-15")
    OJ.close_paper_trade(con, tid, close_value=100.0, closed_on="2026-07-05")
    with pytest.raises(ValueError, match="already closed"):
        OJ.close_paper_trade(con, tid, close_value=50.0,
                             closed_on="2026-07-06")
    with pytest.raises(ValueError, match="No paper trade"):
        OJ.close_paper_trade(con, 999, close_value=1.0)


def test_held_through_earnings_flag(con):
    con.execute("INSERT INTO earnings_dates VALUES ('XYZ','2026-07-05',"
                "'2026-07-01')")
    con.commit()
    tid = OJ.open_paper_trade(con, ticker="XYZ", strategy="SINGLE_LEG",
                              legs=[{"opt_type": "CALL", "side": "SHORT",
                                     "qty": 1, "strike": 100.0,
                                     "expiry": "2026-08-21"}],
                              open_cost=-450.0, opened_on="2026-07-01")
    OJ.close_paper_trade(con, tid, close_value=-200.0, closed_on="2026-07-08")
    g = OJ.grade_trades(con)
    assert g["rows"][0]["held_through_earnings"] is True


def test_list_trades_attaches_legs_newest_first(con):
    t1 = OJ.open_paper_trade(con, ticker="AAA", strategy="SINGLE_LEG",
                             legs=[{"opt_type": "CALL", "side": "LONG",
                                    "qty": 1, "strike": 10.0,
                                    "expiry": "2026-08-21"}],
                             open_cost=50.0, opened_on="2026-07-01")
    t2 = OJ.open_paper_trade(con, ticker="BBB", strategy="STRADDLE",
                             legs=_legs_straddle("2026-08-21"),
                             open_cost=-610.0, opened_on="2026-07-03")
    ts = OJ.list_trades(con)
    assert [t["id"] for t in ts] == [t2, t1]
    assert len(ts[0]["legs"]) == 2 and len(ts[1]["legs"]) == 1
    assert len(OJ.list_trades(con, open_only=True)) == 2
