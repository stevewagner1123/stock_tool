"""Factor-loading tests (built in Phase 5) — the same philosophy as every
suite before it: synthetic data where the right answer is known BY
CONSTRUCTION, so the test documents the math as well as guarding it.

The key trick here: build a ticker whose daily excess return is an EXACT
linear function of the factor series (zero noise). The regression must
then recover the betas to machine precision — if it doesn't, the bug is
in the plumbing (date alignment, percent/decimal conversion, rf
subtraction), which is precisely where factor code goes wrong in the
wild. No network anywhere: the downloader is stubbed with an in-memory
zip, exactly like Phase 2 stubbed yfinance.
"""

from __future__ import annotations
import io
import sqlite3
import zipfile
from datetime import date, timedelta

import pytest

from stocktool.config import SCHEMA_PATH
from stocktool import factors


# ---------------------------------------------------------------------------
# Fixtures & builders
# ---------------------------------------------------------------------------

@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA_PATH.read_text())
    return c


START = date(2024, 1, 1)

# Cycles of coprime-ish lengths so no factor is a linear combination of
# the others over the window (collinearity would make betas unidentifiable
# and ols.py would — correctly — refuse).
MKT = [0.010, -0.008, 0.004, -0.002, 0.006]
SMB = [0.003, -0.002, 0.001, 0.004, -0.003, 0.002]
HML = [0.002, 0.001, -0.003, -0.001]
RF = 0.0001

TRUE = {"alpha": 0.0005, "mkt": 1.2, "smb": 0.4, "hml": -0.3}


def seed_series(con, n_days=61, ticker="AAA"):
    """n_days of factors + a price path whose excess return is EXACTLY
    alpha + 1.2*mkt + 0.4*smb - 0.3*hml. Returns the last date."""
    px = 100.0
    con.execute("INSERT INTO prices VALUES (?,?,?,?)",
                (ticker, START.isoformat(), px, px))
    last = START
    for i in range(1, n_days):
        d = (START + timedelta(days=i)).isoformat()
        mkt, smb, hml = MKT[i % 5], SMB[i % 6], HML[i % 4]
        con.execute("INSERT INTO ff_factors VALUES (?,?,?,?,?)",
                    (d, mkt, smb, hml, RF))
        excess = (TRUE["alpha"] + TRUE["mkt"] * mkt
                  + TRUE["smb"] * smb + TRUE["hml"] * hml)
        px *= 1.0 + (excess + RF)          # r = excess + rf
        con.execute("INSERT INTO prices VALUES (?,?,?,?)", (ticker, d, px, px))
        last = START + timedelta(days=i)
    con.commit()
    return last


def seed_trade(con, opened, closed, ticker="AAA", cost=100.0,
               is_baseline=0):
    con.execute(
        """INSERT INTO decisions (id,decided_on,ticker,action,qty,price)
           VALUES (1,?,?,'BUY',10,?)""", (opened, ticker, cost))
    con.execute(
        """INSERT INTO decisions (id,decided_on,ticker,action,qty,price)
           VALUES (2,?,?,'SELL',10,110)""", (closed, ticker))
    con.execute(
        """INSERT INTO lots (id,buy_decision_id,ticker,opened_on,qty,
                             cost_basis,remaining_qty,is_baseline)
           VALUES (1,1,?,?,10,?,0,?)""",
        (ticker, opened, None if is_baseline else cost, is_baseline))
    con.execute(
        """INSERT INTO closures (id,sell_decision_id,lot_id,qty,sell_price)
           VALUES (1,2,1,10,110)""")
    con.commit()


# ---------------------------------------------------------------------------
# The parser: crusty academic CSV in, honest decimals out
# ---------------------------------------------------------------------------

FRENCH_SAMPLE = """This file was created by CMPT_ME_BEME_RETS using the 202405 CRSP database.
The 1-month TBill return is from Ibbotson and Associates Inc.

,Mkt-RF,SMB,HML,RF
19260701,    0.10,   -0.25,   -0.27,   0.009
19260702,    0.45,   -0.33,   -0.06,   0.009
19270103,  -99.99,    0.10,    0.10,   0.009

Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
1927,   29.47,   -2.55,   -3.75,    3.12

Copyright 2024 Kenneth R. French
"""


def test_parse_french_csv_converts_and_skips():
    rows = factors.parse_french_csv(FRENCH_SAMPLE)
    # 2 daily rows survive: the -99.99 missing-marker row is skipped, the
    # 4-digit annual row fails the 8-digit-date test, prose is ignored.
    assert len(rows) == 2
    d, mkt, smb, hml, rf = rows[0]
    assert d == "1926-07-01"
    assert mkt == pytest.approx(0.0010)     # percent -> decimal, at the door
    assert smb == pytest.approx(-0.0025)
    assert hml == pytest.approx(-0.0027)
    assert rf == pytest.approx(0.00009)


def test_refresh_factors_with_stubbed_download(con, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("F-F_Research_Data_Factors_daily.CSV", FRENCH_SAMPLE)
    monkeypatch.setattr(factors, "_download_zip", lambda *a, **k: buf.getvalue())

    rep = factors.refresh_factors(con)
    assert rep["error"] is None
    assert rep["rows"] == 2
    assert rep["start"] == "1926-07-01" and rep["end"] == "1926-07-02"
    cov = factors.factor_coverage(con)
    assert cov["n"] == 2 and cov["end"] == "1926-07-02"


def test_refresh_factors_degrades_on_network_failure(con, monkeypatch):
    def boom(*a, **k):
        raise OSError("no route to Dartmouth")
    monkeypatch.setattr(factors, "_download_zip", boom)
    rep = factors.refresh_factors(con)
    # best-effort like marketdata: a report, never an exception
    assert rep["rows"] == 0 and "fetch failed" in rep["error"]


# ---------------------------------------------------------------------------
# Loadings: exact recovery on noiseless data
# ---------------------------------------------------------------------------

def test_loadings_recover_known_betas(con):
    last = seed_series(con)
    seed_trade(con, START.isoformat(), last.isoformat())
    out = factors.closure_loadings(con)

    assert not any(out["excluded"].values())
    assert len(out["rows"]) == 1
    row = out["rows"][0]
    # zero noise -> machine-precision recovery, or the plumbing is wrong
    assert row["beta_mkt_rf"] == pytest.approx(TRUE["mkt"], abs=1e-9)
    assert row["beta_smb"] == pytest.approx(TRUE["smb"], abs=1e-9)
    assert row["beta_hml"] == pytest.approx(TRUE["hml"], abs=1e-9)
    assert row["alpha_daily"] == pytest.approx(TRUE["alpha"], abs=1e-12)
    assert row["alpha_annual"] == pytest.approx(TRUE["alpha"] * 252, abs=1e-9)
    assert row["r2"] == pytest.approx(1.0, abs=1e-12)
    assert row["n_days"] == 60          # 61 prices -> 60 daily returns


def test_short_window_refused(con):
    last = seed_series(con)
    # 10-day hold: 9 observations << MIN_OBS. A loading from 9 daily
    # returns would be decoration, so the row must be absent AND counted.
    seed_trade(con, START.isoformat(), (START + timedelta(days=10)).isoformat())
    out = factors.closure_loadings(con)
    assert out["rows"] == []
    assert out["excluded"]["window_too_short"] == 1
    assert last is not None  # series exists; refusal was about the window


def test_no_factor_coverage_excluded(con):
    # Prices exist for the window but the factor library hasn't published
    # it yet (the real-world publication lag) -> excluded and counted.
    seed_series(con)
    con.execute("DELETE FROM ff_factors")           # simulate: no coverage
    con.execute("INSERT INTO ff_factors VALUES ('2023-06-01',0.01,0.0,0.0,0.0)")
    con.commit()
    seed_trade(con, START.isoformat(),
               (START + timedelta(days=60)).isoformat())
    out = factors.closure_loadings(con)
    assert out["rows"] == []
    assert out["excluded"]["no_factor_coverage"] == 1
    assert out["factors_end"] == "2023-06-01"


def test_cache_gap_pairs_dropped_and_counted(con):
    last = seed_series(con)
    # Punch an 8-day hole in the PRICE cache (factors intact): the return
    # spanning the hole covers many trading days while the factor row
    # covers one — misaligned, so it must be dropped and counted, and the
    # surviving observations must still fit.
    lo = (START + timedelta(days=25)).isoformat()
    hi = (START + timedelta(days=32)).isoformat()
    con.execute("DELETE FROM prices WHERE on_date>=? AND on_date<=?", (lo, hi))
    con.commit()
    seed_trade(con, START.isoformat(), last.isoformat())
    out = factors.closure_loadings(con)
    assert len(out["rows"]) == 1
    row = out["rows"][0]
    assert row["dropped_gap"] == 1
    # betas still recovered exactly: dropping a misaligned pair loses
    # information but introduces no bias
    assert row["beta_mkt_rf"] == pytest.approx(TRUE["mkt"], abs=1e-9)


def test_unknown_basis_excluded(con):
    last = seed_series(con)
    seed_trade(con, START.isoformat(), last.isoformat(), is_baseline=1)
    out = factors.closure_loadings(con)
    assert out["rows"] == []
    assert out["excluded"]["unknown_basis"] == 1
