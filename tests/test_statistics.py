"""Statistics & regression tests (built in Phase 4) — the hand-rolled
statistics must (1) match hand math on
tiny cases and (2) match statsmodels/scipy on realistic ones. Trusting a
library is fine; trusting it before reproducing it is the thing this
project exists to avoid.

Self-contained: builds its own in-memory schema, no network, no fixtures
shared with earlier phases.
"""

import math
import random
import sqlite3

import pytest

from stocktool import ols
from stocktool import hypotheses as HYP


# ===========================================================================
# The Student-t machinery
# ===========================================================================

def test_t_cdf_symmetry_and_center():
    assert ols.t_cdf(0.0, 10) == pytest.approx(0.5)
    assert ols.t_cdf(1.5, 7) + ols.t_cdf(-1.5, 7) == pytest.approx(1.0)


def test_t_cdf_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    for t in (-3.2, -1.0, 0.3, 1.96, 2.75):
        for df in (3, 10, 29, 120):
            assert ols.t_cdf(t, df) == pytest.approx(
                scipy_stats.t.cdf(t, df), abs=1e-10)


def test_t_ppf_inverts_cdf_and_matches_known_critical_value():
    # the famous two-sided 95% critical value at df=10 is 2.228
    assert ols.t_ppf(0.975, 10) == pytest.approx(2.2281, abs=1e-3)
    for p in (0.6, 0.9, 0.975, 0.999):
        assert ols.t_cdf(ols.t_ppf(p, 17), 17) == pytest.approx(p, abs=1e-9)


def test_incomplete_beta_edges():
    assert ols.regularized_incomplete_beta(2.0, 3.0, 0.0) == 0.0
    assert ols.regularized_incomplete_beta(2.0, 3.0, 1.0) == 1.0
    # I_x(1,1) is the uniform CDF: exactly x
    assert ols.regularized_incomplete_beta(1.0, 1.0, 0.37) == pytest.approx(0.37)


# ===========================================================================
# OLS core
# ===========================================================================

def _synthetic(n=40, seed=7, noise=0.05):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        conv = rng.randint(1, 5)
        vix = rng.uniform(12, 35)
        eps = rng.gauss(0, noise)
        X.append([float(conv), vix])
        # true model: alpha = 0.01 + 0.02*conviction - 0.003*vix + noise
        y.append(0.01 + 0.02 * conv - 0.003 * vix + eps)
    return X, y


def test_ols_recovers_exact_coefficients_without_noise():
    X, y = _synthetic(noise=0.0)
    r = ols.fit(X, y, names=["conviction", "vix"])
    b = {c["name"]: c["beta"] for c in r["coef"]}
    assert b["intercept"] == pytest.approx(0.01, abs=1e-9)
    assert b["conviction"] == pytest.approx(0.02, abs=1e-9)
    assert b["vix"] == pytest.approx(-0.003, abs=1e-9)
    assert r["r2"] == pytest.approx(1.0)


def test_ols_matches_statsmodels_betas_ses_and_pvalues():
    sm = pytest.importorskip("statsmodels.api")
    X, y = _synthetic(noise=0.05)
    ours = ols.fit(X, y, names=["conviction", "vix"])

    import numpy as np
    Xsm = sm.add_constant(np.array(X))
    model = sm.OLS(np.array(y), Xsm).fit()
    robust = sm.OLS(np.array(y), Xsm).fit(cov_type="HC1")

    for j, c in enumerate(ours["coef"]):
        assert c["beta"] == pytest.approx(model.params[j], rel=1e-8)
        assert c["se_classical"] == pytest.approx(model.bse[j], rel=1e-8)
        assert c["se_robust"] == pytest.approx(robust.bse[j], rel=1e-6)
    assert ours["r2"] == pytest.approx(model.rsquared, rel=1e-10)
    # p-values: ours use robust SE with t(dof); statsmodels HC1 defaults to
    # normal-based p — recompute theirs on the t to compare apples to apples
    from scipy import stats as ss
    for j, c in enumerate(ours["coef"]):
        t = robust.params[j] / robust.bse[j]
        p_ref = 2 * (1 - ss.t.cdf(abs(t), ours["dof"]))
        assert c["p"] == pytest.approx(p_ref, abs=1e-8)


def test_ols_refuses_collinear_and_names_the_column():
    X = [[float(i), 2.0 * i] for i in range(1, 31)]  # col2 = 2*col1
    y = [0.1 * i for i in range(1, 31)]
    with pytest.raises(ols.OLSError, match="collinear"):
        ols.fit(X, y, names=["a", "b_is_2a"])


def test_ols_guardrails_features_and_dof():
    X, y = _synthetic(n=40)
    X5 = [row + [1.0, 2.0, 3.0] for row in X]
    with pytest.raises(ols.OLSError, match="guardrail"):
        ols.fit(X5, y, names=["a", "b", "c", "d", "e"])
    Xs, ys = _synthetic(n=12)
    with pytest.raises(ols.OLSError, match="degrees of freedom"):
        ols.fit(Xs, ys, names=["conviction", "vix"])


def test_ci_construction_is_beta_plus_minus_tcrit_se():
    X, y = _synthetic()
    r = ols.fit(X, y, names=["conviction", "vix"])
    c = r["coef"][1]
    assert c["ci_low"] == pytest.approx(c["beta"] - r["t_crit"] * c["se_robust"])
    assert c["ci_high"] == pytest.approx(c["beta"] + r["t_crit"] * c["se_robust"])


# ===========================================================================
# Welch's t-test
# ===========================================================================

def test_welch_matches_scipy():
    ss = pytest.importorskip("scipy.stats")
    rng = random.Random(3)
    a = [rng.gauss(0.05, 0.10) for _ in range(9)]
    b = [rng.gauss(0.00, 0.25) for _ in range(21)]
    w = ols.welch_test(a, b)
    ref = ss.ttest_ind(a, b, equal_var=False)
    assert w["t"] == pytest.approx(ref.statistic, rel=1e-10)
    assert w["p"] == pytest.approx(ref.pvalue, rel=1e-8)


def test_welch_hand_math_tiny_case():
    # a = [1,2,3]: mean 2, var 1.  b = [2,4,6]: mean 4, var 4.
    # se^2 = 1/3 + 4/3 = 5/3;  t = (2-4)/sqrt(5/3)
    w = ols.welch_test([1, 2, 3], [2, 4, 6])
    assert w["diff"] == pytest.approx(-2.0)
    assert w["t"] == pytest.approx(-2.0 / math.sqrt(5.0 / 3.0))


def test_welch_refuses_tiny_groups():
    with pytest.raises(ols.OLSError, match="anecdote"):
        ols.welch_test([0.1, 0.2], [0.0, 0.1, 0.2, 0.3])


def test_mean_ci_refuses_below_three():
    assert ols.mean_ci([0.1, 0.2]) is None
    ci = ols.mean_ci([0.1, 0.2, 0.3])
    assert ci["mean"] == pytest.approx(0.2)
    assert ci["ci_low"] < 0.2 < ci["ci_high"]


# ===========================================================================
# Dataset builder — synthetic ledger with hand-checkable alpha
# ===========================================================================

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE decisions (
    id INTEGER PRIMARY KEY, decided_on TEXT NOT NULL, ticker TEXT NOT NULL,
    action TEXT NOT NULL, qty REAL NOT NULL, price REAL NOT NULL,
    conviction INTEGER, thesis TEXT, thesis_raw TEXT, horizon TEXT,
    note TEXT, is_real INTEGER NOT NULL DEFAULT 1,
    is_discretionary INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'app', source_row INTEGER, quality_flags TEXT);
CREATE TABLE lots (
    id INTEGER PRIMARY KEY, buy_decision_id INTEGER, ticker TEXT NOT NULL,
    opened_on TEXT NOT NULL, qty REAL NOT NULL, cost_basis REAL,
    remaining_qty REAL NOT NULL, is_baseline INTEGER NOT NULL DEFAULT 0);
CREATE TABLE closures (
    id INTEGER PRIMARY KEY, sell_decision_id INTEGER NOT NULL,
    lot_id INTEGER NOT NULL, qty REAL NOT NULL, sell_price REAL NOT NULL);
CREATE TABLE prices (
    ticker TEXT NOT NULL, on_date TEXT NOT NULL, close REAL, adj_close REAL,
    PRIMARY KEY (ticker, on_date));
CREATE TABLE snapshots (
    decision_id INTEGER PRIMARY KEY, spy_close REAL, vix_close REAL,
    mom_30d REAL, mom_90d REAL, pct_off_52w_high REAL);
"""


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def _seed(con):
    con.executescript("""
    INSERT INTO decisions (id,decided_on,ticker,action,qty,price,conviction,thesis,is_discretionary,is_real) VALUES
      (1,'2026-01-02','QS','BUY',10,5.0,4,'Solid State Battery',1,1),
      (2,'2026-03-02','QS','SELL',10,6.0,3,NULL,1,1),          -- discretionary, hand alpha below
      (3,'2026-01-02','AAA','BUY',10,10.0,2,'China',1,1),
      (4,'2026-03-02','AAA','SELL',10,10.5,NULL,NULL,0,1),     -- FORCED sell -> excluded
      (5,'2026-01-02','HYP','BUY',10,10.0,5,'China',1,0),      -- hypothetical buy
      (6,'2026-03-02','HYP','SELL',10,20.0,NULL,NULL,1,0),     -- hypothetical sell -> excluded
      (7,'2026-01-02','NOSPY','BUY',5,10.0,3,NULL,1,1),
      (8,'2020-03-02','NOSPY','SELL',5,12.0,NULL,NULL,1,1);    -- SPY window missing -> excluded

    INSERT INTO lots (id,buy_decision_id,ticker,opened_on,qty,cost_basis,remaining_qty,is_baseline) VALUES
      (1,1,'QS','2026-01-02',10,5.0,0,0),
      (2,3,'AAA','2026-01-02',10,10.0,0,0),
      (3,5,'HYP','2026-01-02',10,10.0,0,0),
      (4,7,'NOSPY','2026-01-02',5,10.0,0,0),
      (5,NULL,'OLD','2026-01-02',7,NULL,0,1);                  -- baseline/unknown basis

    INSERT INTO closures (id,sell_decision_id,lot_id,qty,sell_price) VALUES
      (1,2,1,10,6.0),
      (2,4,2,10,10.5),
      (3,6,3,10,20.0),
      (4,8,4,5,12.0),
      (5,2,5,7,6.0);                                           -- closure on unknown basis

    INSERT INTO prices (ticker,on_date,close,adj_close) VALUES
      ('SPY','2026-01-02',100,100),
      ('SPY','2026-03-02',105,105);

    INSERT INTO snapshots (decision_id,spy_close,vix_close,mom_30d,mom_90d,pct_off_52w_high) VALUES
      (1,100,18.0,0.10,0.25,-0.05);
    """)
    con.commit()


def test_build_dataset_hand_checkable(con):
    _seed(con)
    ds = HYP.build_dataset(con)
    # exactly one usable row: the QS closure
    assert len(ds["rows"]) == 1
    row = ds["rows"][0]
    # your return 5->6 = +20%; SPY 100->105 = +5%; alpha = +15pp
    assert row["alpha"] == pytest.approx(0.15)
    assert row["ret"] == pytest.approx(0.20)
    assert row["spy_ret"] == pytest.approx(0.05)
    # features joined from the BUY decision and its snapshot
    assert row["conviction"] == 4
    assert row["thesis"] == "Solid State Battery"
    assert row["vix"] == pytest.approx(18.0)
    assert row["mom_30d"] == pytest.approx(0.10)
    assert row["days_held"] == 59            # Jan 2 -> Mar 2, 2026
    assert row["position_size"] == pytest.approx(50.0)
    # exclusions all counted, none silent
    assert ds["excluded"] == {"unknown_basis": 1, "forced_sell": 1,
                              "no_spy_window": 1, "hypothetical": 1}
    assert ds["thesis_values"] == ["Solid State Battery"]


# ===========================================================================
# run_regression: missing-feature drops, walk-forward, guardrail integration
# ===========================================================================

def _fake_rows(n=40, seed=11, noise=0.03, vix_for_all=True):
    """Rows shaped like build_dataset output with a KNOWN linear truth:
    alpha = 0.02*conviction - 0.002*vix + noise."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        conv = rng.randint(1, 5)
        vix = rng.uniform(12, 35) if (vix_for_all or i % 4) else None
        alpha = (0.02 * conv - 0.002 * (vix if vix is not None else 20.0)
                 + rng.gauss(0, noise))
        rows.append({
            "closure_id": i, "ticker": f"T{i%5}",
            "opened_on": f"2025-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}",
            "closed_on": "2026-01-01",
            "alpha": alpha, "ret": alpha, "spy_ret": 0.0,
            "conviction": conv, "thesis": "China" if i % 3 == 0 else "Other",
            "horizon": "MONTHS", "position_size": 100.0 + i,
            "days_held": 30 + i, "vix": vix,
            "mom_30d": 0.0, "mom_90d": 0.0, "pct_off_52w_high": -0.1,
        })
    return rows


def test_run_regression_counts_dropped_missing_rows():
    rows = _fake_rows(vix_for_all=False)          # every 4th row lacks vix
    r = HYP.run_regression(rows, ["conviction", "vix"])
    assert r["dropped_missing"] == 10
    assert r["n"] == 30


def test_run_regression_recovers_signal_and_walks_forward():
    rows = _fake_rows(n=60, noise=0.01)
    r = HYP.run_regression(rows, ["conviction", "vix"])
    b = {c["name"]: c for c in r["coef"]}
    assert b["conviction"]["beta"] == pytest.approx(0.02, abs=0.005)
    assert not b["conviction"]["spans_zero"]
    wf = r["walk_forward"]
    assert "skipped" not in wf
    assert wf["n_train"] == 42 and wf["n_test"] == 18
    # a real signal with tiny noise must beat predict-the-mean out of sample
    assert wf["beats_baseline"] is True
    assert wf["rmse_model"] < wf["rmse_naive"]


def test_walk_forward_splits_by_time_not_randomly():
    rows = _fake_rows(n=60, noise=0.01)
    r = HYP.run_regression(rows, ["conviction"])
    split = r["walk_forward"]["split_date"]
    dates = sorted(row["opened_on"] for row in rows)
    assert split == dates[42]                    # the 70% boundary, in time


def test_walk_forward_skips_when_too_small():
    rows = _fake_rows(n=16, noise=0.01)
    r = HYP.run_regression(rows, ["conviction"])
    assert "skipped" in r["walk_forward"]


def test_run_regression_flags_hindsight_features():
    rows = _fake_rows(n=40)
    r = HYP.run_regression(rows, ["conviction", "days_held"])
    assert r["uses_hindsight"] == ["days_held"]


def test_run_regression_rejects_unknown_feature():
    with pytest.raises(ols.OLSError, match="unknown feature"):
        HYP.run_regression(_fake_rows(), ["conviction", "astrology"])


# ===========================================================================
# Hypothesis tab engine
# ===========================================================================

def test_hypothesis_not_testable_below_three_per_side():
    rows = _fake_rows(n=40)
    out = HYP.test_hypothesis(rows, {"ticker": "NOPE"})
    assert out["testable"] is False
    assert "anecdote" in out["verdict"]


def test_hypothesis_spans_zero_reads_consistent_with_luck():
    rng = random.Random(5)
    rows = _fake_rows(n=40, noise=0.0)
    for row in rows:                              # pure noise, no group effect
        row["alpha"] = rng.gauss(0, 0.1)
    out = HYP.test_hypothesis(rows, {"thesis": "China"})
    assert out["testable"] is True
    assert out["welch"]["spans_zero"] is True
    assert "Consistent with luck" in out["verdict"]


def test_hypothesis_supported_when_effect_is_real():
    rows = _fake_rows(n=60, noise=0.01)
    for row in rows:                              # inject a big China effect
        row["alpha"] = 0.30 if row["thesis"] == "China" else 0.00
        row["alpha"] += random.Random(row["closure_id"]).gauss(0, 0.01)
    out = HYP.test_hypothesis(rows, {"thesis": "China"})
    assert out["testable"] is True
    assert out["welch"]["spans_zero"] is False
    assert "Supported" in out["verdict"]
    assert "CI" in out["verdict"]                 # never a bare point estimate


def test_hypothesis_combined_spec_and_description():
    spec = {"min_conviction": 4, "thesis": "China"}
    assert HYP.describe_spec(spec) == "conviction ≥ 4 AND thesis = China"
    rows = _fake_rows(n=60)
    out = HYP.test_hypothesis(rows, spec)
    matches = [r for r in rows
               if r["thesis"] == "China" and (r["conviction"] or 0) >= 4]
    assert out["n_group"] == len(matches)


# ===========================================================================
# Conviction calibration with intervals
# ===========================================================================

def test_conviction_calibration_ci_small_buckets_get_no_interval():
    rows = [
        {"conviction": 3, "alpha": 0.10}, {"conviction": 3, "alpha": -0.02},
        {"conviction": 3, "alpha": 0.04},
        {"conviction": 5, "alpha": 0.30}, {"conviction": 5, "alpha": 0.20},
        {"conviction": None, "alpha": 9.9},       # ignored
    ]
    cal = HYP.conviction_calibration_ci(rows)
    by = {c["conviction"]: c for c in cal}
    assert by[3]["n"] == 3 and by[3]["ci_low"] is not None
    assert by[3]["mean_alpha"] == pytest.approx(0.04)
    assert by[3]["ci_low"] < 0.04 < by[3]["ci_high"]
    assert by[5]["n"] == 2 and by[5]["ci_low"] is None   # no fake error bars
    assert None not in by
