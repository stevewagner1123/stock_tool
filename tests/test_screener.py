"""Screener tests (built in Phase 5).

Two things are on trial here:

1. THE HARD RULE — Phase 4 let hindsight features into regressions with a
   ⚠ label; the screener must REFUSE them outright, and must refuse to
   impute a missing candidate value. Refusals are behavior, so they get
   tests, same as results.

2. THE PREDICTION MATH — the ledger is built so alpha is an EXACT linear
   function of the features; the profile's point estimate must then match
   arithmetic done by hand. The prediction's standard error (x'Cov x with
   the HC1 covariance) is cross-checked against statsmodels on noisy
   data — the same only-trust-a-library-you've-reproduced ritual as
   Phase 4.
"""

from __future__ import annotations
import sqlite3
from datetime import date, timedelta

import pytest

from stocktool.config import SCHEMA_PATH
from stocktool import ols, screener
from stocktool.hypotheses import build_dataset


# ---------------------------------------------------------------------------
# Ledger builder: 40 closures, alpha = 0.001 + 0.01*conviction + 0.2*mom_90d
# ---------------------------------------------------------------------------

START = date(2024, 1, 1)
MOMS = [0.02, 0.05, -0.01, 0.08]     # cycle len 4 vs conviction len 5 ->
N = 40                               # all 20 combos appear twice in 40 rows


def true_alpha(conv: int, mom: float) -> float:
    return 0.001 + 0.01 * conv + 0.2 * mom


def make_ledger(noise=None) -> sqlite3.Connection:
    """noise: optional list of per-row alpha perturbations."""
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA_PATH.read_text())

    # SPY flat at 400 across the whole span -> spy_ret = 0 -> alpha == ret,
    # which lets the test SET each row's alpha via its sell price.
    d = START - timedelta(days=5)
    while d <= START + timedelta(days=N + 40):
        con.execute("INSERT INTO prices VALUES ('SPY',?,400,400)",
                    (d.isoformat(),))
        d += timedelta(days=1)

    for i in range(N):
        conv = (i % 5) + 1
        mom = MOMS[i % 4]
        a = true_alpha(conv, mom) + (noise[i] if noise else 0.0)
        opened = (START + timedelta(days=i)).isoformat()
        closed = (START + timedelta(days=i + 30)).isoformat()
        buy, sell, lot = 2 * i + 1, 2 * i + 2, i + 1
        con.execute(
            """INSERT INTO decisions
               (id,decided_on,ticker,action,qty,price,conviction,thesis)
               VALUES (?,?,?,'BUY',10,100,?,?)""",
            (buy, opened, f"T{i:02d}", conv, "Growth"))
        con.execute(
            """INSERT INTO decisions (id,decided_on,ticker,action,qty,price)
               VALUES (?,?,?,'SELL',10,?)""",
            (sell, closed, f"T{i:02d}", 100 * (1 + a)))
        con.execute(
            """INSERT INTO lots (id,buy_decision_id,ticker,opened_on,qty,
                                 cost_basis,remaining_qty,is_baseline)
               VALUES (?,?,?,?,10,100,0,0)""",
            (lot, buy, f"T{i:02d}", opened))
        con.execute(
            """INSERT INTO closures (id,sell_decision_id,lot_id,qty,sell_price)
               VALUES (?,?,?,10,?)""",
            (lot, sell, lot, 100 * (1 + a)))
        con.execute(
            """INSERT INTO snapshots
               (decision_id,spy_close,vix_close,mom_30d,mom_90d,pct_off_52w_high)
               VALUES (?,400,20.0,?,?,-0.10)""",
            (buy, mom / 3, mom))
    con.commit()
    return con


# ---------------------------------------------------------------------------
# Refusals — the hard rule and the no-imputation rule
# ---------------------------------------------------------------------------

def test_screen_features_exclude_hindsight():
    assert "days_held" not in screener.SCREEN_FEATURES
    assert "conviction" in screener.SCREEN_FEATURES


def test_hindsight_feature_refused():
    con = make_ledger()
    cand = {"conviction": 4, "days_held": 90}
    with pytest.raises(ols.OLSError, match="not knowable at entry"):
        screener.profile(con, cand, ["conviction", "days_held"])


def test_missing_candidate_value_refused():
    con = make_ledger()
    cand = {"conviction": 4, "mom_90d": None}   # context fetch failed
    with pytest.raises(ols.OLSError, match="mom_90d"):
        screener.profile(con, cand, ["conviction", "mom_90d"])


def test_thin_dataset_refusal_propagates():
    # 12 rows with 2 features -> 9 residual df < 10: ols must refuse and
    # the screener must NOT catch/soften that refusal.
    con = make_ledger()
    con.execute("DELETE FROM closures WHERE id > 12")
    con.commit()
    with pytest.raises(ols.OLSError, match="degrees of freedom"):
        screener.profile(con, {"conviction": 4, "mom_90d": 0.05},
                         ["conviction", "mom_90d"])


# ---------------------------------------------------------------------------
# The prediction: exact on noiseless data, cross-checked when noisy
# ---------------------------------------------------------------------------

def test_prediction_matches_hand_math():
    con = make_ledger()
    cand = screener.candidate_from_snapshot(
        {"mom_90d": 0.05, "mom_30d": 0.05 / 3, "vix_close": 20.0,
         "pct_off_52w_high": -0.10, "spy_close": 400.0}, conviction=4)
    out = screener.profile(con, cand, ["conviction", "mom_90d"])

    # alpha = 0.001 + 0.01*4 + 0.2*0.05 = 0.051, by hand
    assert out["pred_alpha"] == pytest.approx(0.051, abs=1e-9)
    assert out["n"] == N
    # noiseless data -> the fitted line IS the truth -> intervals collapse
    assert out["se_mean"] == pytest.approx(0.0, abs=1e-8)
    lo, hi = out["ci_mean"]
    assert lo <= out["pred_alpha"] <= hi
    # a perfect in-sample fit must also predict the future rows perfectly
    assert out["walk_forward"]["beats_baseline"] is True


def test_prediction_se_cross_checked_against_statsmodels():
    import numpy as np
    import statsmodels.api as sm

    noise = [((i * 37) % 11 - 5) / 1000 for i in range(N)]  # deterministic
    con = make_ledger(noise=noise)
    cand = {"conviction": 4, "mom_90d": 0.05}
    out = screener.profile(con, cand, ["conviction", "mom_90d"])

    rows = build_dataset(con)["rows"]
    X = np.column_stack([np.ones(len(rows)),
                         [r["conviction"] for r in rows],
                         [r["mom_90d"] for r in rows]])
    y = np.array([r["alpha"] for r in rows])
    res = sm.OLS(y, X).fit(cov_type="HC1")
    x0 = np.array([1.0, 4.0, 0.05])
    se_sm = float(np.sqrt(x0 @ res.cov_params() @ x0))

    assert out["se_mean"] == pytest.approx(se_sm, rel=1e-8)
    assert out["pred_alpha"] == pytest.approx(float(x0 @ res.params), rel=1e-10)
    # the single-trade interval must be strictly wider: it adds the
    # residual scatter an individual trade lives inside
    assert out["se_single"] > out["se_mean"]


def test_cov_robust_diagonal_matches_reported_se():
    noise = [((i * 23) % 7 - 3) / 500 for i in range(N)]
    con = make_ledger(noise=noise)
    reg = screener.profile(con, {"conviction": 3, "mom_90d": 0.02},
                           ["conviction", "mom_90d"])["regression"]
    for j, c in enumerate(reg["coef"]):
        assert reg["cov_robust"][j][j] == pytest.approx(c["se_robust"] ** 2,
                                                        rel=1e-12)


# ---------------------------------------------------------------------------
# Comparables — the non-parametric second opinion
# ---------------------------------------------------------------------------

def test_comparables_finds_exact_profile_first():
    con = make_ledger()
    rows = build_dataset(con)["rows"]
    cand = {"conviction": 5, "mom_90d": 0.08}
    comp = screener.comparables(rows, cand, ["conviction", "mom_90d"])
    # (conviction 5, mom 0.08) occurs at i ≡ 9 (mod 20) -> exactly twice
    assert comp["rows"][0]["distance"] == pytest.approx(0.0, abs=1e-12)
    assert comp["rows"][1]["distance"] == pytest.approx(0.0, abs=1e-12)
    assert comp["rows"][2]["distance"] > 0
    # distances must be sorted ascending — nearest first, by contract
    ds = [r["distance"] for r in comp["rows"]]
    assert ds == sorted(ds)
    assert comp["mean_ci"] is not None          # 10 neighbors >= 3
    assert comp["skipped_missing"] == 0


def test_comparables_ci_refuses_under_3():
    con = make_ledger()
    rows = build_dataset(con)["rows"][:2]
    comp = screener.comparables(rows, {"conviction": 3, "mom_90d": 0.02},
                                ["conviction", "mom_90d"])
    assert len(comp["rows"]) == 2
    assert comp["mean_ci"] is None      # an interval on 2 points is fiction


def test_comparables_zero_variance_feature_flagged():
    con = make_ledger()
    rows = build_dataset(con)["rows"]
    # vix is constant 20.0 across the ledger: it carries no distance
    # information and must be reported as such, not divided by zero
    comp = screener.comparables(rows, {"vix": 20.0}, ["vix"])
    assert comp["zero_variance"] == ["vix"]
    assert len(comp["rows"]) == screener.N_COMPARABLES
