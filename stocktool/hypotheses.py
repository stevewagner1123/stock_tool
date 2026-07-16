"""Phase 4 — turning the ledger into a regression dataset, honestly.

This module is the bridge between the database and ols.py. It answers
three questions, each with its own function:

  build_dataset()      What are the usable observations, and — just as
                       important — what got EXCLUDED and why?
  run_regression()     Which decision-time features correlate with alpha,
                       with confidence intervals as the headline?
  test_hypothesis()    Does a specific belief ("my high-conviction China
                       trades outperform") survive contact with the data?

THE UNIT OF OBSERVATION
-----------------------
One row per known-basis, discretionary closure: the same rows Phase 3's
buy scorecard grades. The target is that closure's alpha — your fill-to-
fill return minus SPY's adj_close return over the IDENTICAL window. The
features are what you KNEW AT ENTRY: conviction, thesis, horizon,
position size, and the market snapshot captured when you logged the buy
(VIX, 30/90-day momentum, distance off the 52-week high).

That last clause is the whole discipline: a feature the regression is
allowed to see must have been knowable on the buy date. Days-held is the
one deliberate exception — it's a property of the completed trade, useful
for "do my longer holds do better?", and it's labeled as such in the UI.

EXCLUSIONS (counted, never silent)
----------------------------------
* unknown cost basis  -> no return exists to regress on (design rule #3)
* forced sells        -> the exit date wasn't a choice, so the window —
                         and therefore the alpha — wasn't either. Grading
                         it would score your wedding, not your judgment.
* missing SPY prices  -> no counterfactual, no alpha
* missing snapshot    -> row survives with those features None; it drops
                         only from models that USE those features (also
                         counted, per model, as `dropped_missing`)

CORRELATION IS NOT A TRADING SIGNAL
-----------------------------------
Even a clean coefficient here means "in ~30 past trades, this feature
moved together with alpha." It is a mirror for your own behavior, not a
forecast. The walk-forward check below exists to make that concrete: a
model that can't beat "just predict the average" on trades it hasn't
seen has learned nothing portable.
"""

from __future__ import annotations
import sqlite3
from datetime import date

from .counterfactual import px, window_return
from . import ols

# ---------------------------------------------------------------------------
# The feature catalog — single source of truth for the UI and the engine.
# key -> (label, knowable-at-entry?, description)
# ---------------------------------------------------------------------------
FEATURES: dict[str, dict] = {
    "conviction": {
        "label": "Conviction (1–5)",
        "at_entry": True,
        "desc": "Your own stated confidence when you logged the buy.",
    },
    "mom_30d": {
        "label": "30-day momentum at entry",
        "at_entry": True,
        "desc": "The ticker's trailing 30-day return when you bought "
                "(from the decision-time snapshot).",
    },
    "mom_90d": {
        "label": "90-day momentum at entry",
        "at_entry": True,
        "desc": "Trailing 90-day return at entry (snapshot).",
    },
    "vix": {
        "label": "VIX at entry",
        "at_entry": True,
        "desc": "Market fear gauge on the buy date (snapshot).",
    },
    "pct_off_52w_high": {
        "label": "% off 52-week high at entry",
        "at_entry": True,
        "desc": "How far below its 52-week high the ticker sat at entry "
                "(snapshot). Buying dips vs buying strength, quantified.",
    },
    "position_size": {
        "label": "Position size ($ at cost)",
        "at_entry": True,
        "desc": "qty × cost basis for the closed shares. Tests whether "
                "you size up on your better or worse ideas.",
    },
    "days_held": {
        "label": "Days held",
        "at_entry": False,
        "desc": "Length of the completed holding window. NOT knowable at "
                "entry — use for self-diagnosis, never for a screener.",
    },
}


def build_dataset(con: sqlite3.Connection) -> dict:
    """One candidate row per closure; exclusions counted by reason.

    Returns {"rows": [...], "excluded": {reason: count}, "thesis_values": [...]}.
    Each row carries the target (`alpha`), every catalog feature (None when
    unknowable), and identity fields for display/filtering.
    """
    excluded = {"unknown_basis": 0, "forced_sell": 0, "no_spy_window": 0,
                "hypothetical": 0}
    rows: list[dict] = []

    q = con.execute(
        """SELECT c.id            AS closure_id,
                  c.qty           AS qty,
                  c.sell_price    AS sell_price,
                  l.cost_basis    AS cost_basis,
                  l.is_baseline   AS is_baseline,
                  l.ticker        AS ticker,
                  l.opened_on     AS opened_on,
                  sd.decided_on   AS closed_on,
                  sd.is_discretionary AS sell_discretionary,
                  sd.is_real      AS sell_is_real,
                  bd.conviction   AS conviction,
                  bd.thesis       AS thesis,
                  bd.horizon      AS horizon,
                  bd.is_real      AS buy_is_real,
                  sn.vix_close    AS vix,
                  sn.mom_30d      AS mom_30d,
                  sn.mom_90d      AS mom_90d,
                  sn.pct_off_52w_high AS pct_off_52w_high
             FROM closures c
             JOIN lots l        ON l.id = c.lot_id
             JOIN decisions sd  ON sd.id = c.sell_decision_id
        LEFT JOIN decisions bd  ON bd.id = l.buy_decision_id
        LEFT JOIN snapshots sn  ON sn.decision_id = l.buy_decision_id
            ORDER BY l.opened_on, c.id"""
    ).fetchall()

    for r in q:
        if r["is_baseline"] or r["cost_basis"] is None:
            excluded["unknown_basis"] += 1
            continue
        if (r["buy_is_real"] is not None and not r["buy_is_real"]) or \
                not r["sell_is_real"]:
            excluded["hypothetical"] += 1
            continue
        if not r["sell_discretionary"]:
            excluded["forced_sell"] += 1
            continue
        spy = window_return(con, "SPY", r["opened_on"], r["closed_on"])
        if spy is None:
            excluded["no_spy_window"] += 1
            continue
        ret = r["sell_price"] / r["cost_basis"] - 1.0
        rows.append({
            "closure_id": r["closure_id"],
            "ticker": r["ticker"],
            "opened_on": r["opened_on"],
            "closed_on": r["closed_on"],
            "alpha": ret - spy,
            "ret": ret,
            "spy_ret": spy,
            # features
            "conviction": r["conviction"],
            "thesis": r["thesis"],
            "horizon": r["horizon"],
            "position_size": r["qty"] * r["cost_basis"],
            "days_held": (date.fromisoformat(r["closed_on"])
                          - date.fromisoformat(r["opened_on"])).days,
            "vix": r["vix"],
            "mom_30d": r["mom_30d"],
            "mom_90d": r["mom_90d"],
            "pct_off_52w_high": r["pct_off_52w_high"],
        })

    thesis_values = sorted({row["thesis"] for row in rows if row["thesis"]})
    return {"rows": rows, "excluded": excluded, "thesis_values": thesis_values}


# ---------------------------------------------------------------------------
# Regression on the dataset
# ---------------------------------------------------------------------------

def _matrix(rows: list[dict], features: list[str]):
    """Design matrix for the chosen features, dropping rows with any missing
    value — and counting the drops, because a shrinking denominator must
    always announce itself."""
    X, y, kept = [], [], []
    dropped = 0
    for row in rows:
        vals = [row.get(f) for f in features]
        if any(v is None for v in vals) or row["alpha"] is None:
            dropped += 1
            continue
        X.append([float(v) for v in vals])
        y.append(float(row["alpha"]))
        kept.append(row)
    return X, y, kept, dropped


def run_regression(rows: list[dict], features: list[str],
                   conf: float = 0.95) -> dict:
    """Fit alpha ~ features with the ols.py guardrails, then walk-forward.

    The result's `walk_forward` block is the honesty check: rows are split
    BY TIME (fit on the earliest 70% of buys, predict the rest), never
    randomly — random splits leak the future into the past and flatter
    every model. `beats_baseline` compares the model's out-of-sample RMSE
    to simply predicting the training mean. False is a perfectly common,
    perfectly honest answer at this sample size.
    """
    unknown = [f for f in features if f not in FEATURES]
    if unknown:
        raise ols.OLSError(f"unknown feature(s): {', '.join(unknown)}")
    X, y, kept, dropped = _matrix(rows, features)
    result = ols.fit(X, y, names=features, conf=conf)
    result["dropped_missing"] = dropped
    result["features"] = features
    result["uses_hindsight"] = [f for f in features
                                if not FEATURES[f]["at_entry"]]

    # ---- walk-forward validation (fit past, test future) ----
    order = sorted(range(len(kept)), key=lambda i: kept[i]["opened_on"])
    Xs = [X[i] for i in order]
    ys = [y[i] for i in order]
    n = len(ys)
    n_train = int(n * 0.7)
    n_test = n - n_train
    wf: dict = {"n_train": n_train, "n_test": n_test}
    min_train_df = ols.MIN_RESID_DF + len(features) + 1
    if n_test < 5 or n_train < min_train_df:
        wf["skipped"] = (
            f"Needs ≥5 test rows and ≥{min_train_df} training rows "
            f"(have {n_test} and {n_train}). At this sample size an "
            "out-of-sample score would be noise grading noise."
        )
    else:
        train_fit = ols.fit(Xs[:n_train], ys[:n_train], names=features,
                            conf=conf)
        preds = ols.predict(train_fit, Xs[n_train:])
        actual = ys[n_train:]
        rmse_model = (sum((p - a) ** 2 for p, a in zip(preds, actual))
                      / n_test) ** 0.5
        mu = sum(ys[:n_train]) / n_train
        rmse_naive = (sum((mu - a) ** 2 for a in actual) / n_test) ** 0.5
        wf.update({
            "split_date": kept[order[n_train]]["opened_on"],
            "rmse_model": rmse_model,
            "rmse_naive": rmse_naive,
            "beats_baseline": rmse_model < rmse_naive,
        })
    result["walk_forward"] = wf
    return result


# ---------------------------------------------------------------------------
# The hypothesis tab's engine
# ---------------------------------------------------------------------------

def _matches(row: dict, spec: dict) -> bool:
    if spec.get("min_conviction") is not None:
        if row["conviction"] is None or row["conviction"] < spec["min_conviction"]:
            return False
    if spec.get("thesis"):
        if row["thesis"] != spec["thesis"]:
            return False
    if spec.get("ticker"):
        if row["ticker"] != spec["ticker"]:
            return False
    if spec.get("horizon"):
        if row["horizon"] != spec["horizon"]:
            return False
    return True


def describe_spec(spec: dict) -> str:
    parts = []
    if spec.get("min_conviction") is not None:
        parts.append(f"conviction ≥ {spec['min_conviction']}")
    if spec.get("thesis"):
        parts.append(f"thesis = {spec['thesis']}")
    if spec.get("ticker"):
        parts.append(f"ticker = {spec['ticker']}")
    if spec.get("horizon"):
        parts.append(f"horizon = {spec['horizon']}")
    return " AND ".join(parts) if parts else "(everything)"


def test_hypothesis(rows: list[dict], spec: dict, conf: float = 0.95) -> dict:
    """Belief -> Welch's t-test of alpha inside the group vs outside it.

    The verdict text encodes the honesty rules, in order of severity:
      * either side < 3           -> not testable, only an anecdote
      * CI on the difference spans 0 -> "consistent with luck"
      * otherwise                 -> a difference, stated WITH its interval
    The point estimate never appears without its interval.
    """
    group = [r["alpha"] for r in rows if _matches(r, spec)]
    rest = [r["alpha"] for r in rows if not _matches(r, spec)]
    out: dict = {"spec": spec, "spec_text": describe_spec(spec),
                 "n_group": len(group), "n_rest": len(rest)}

    if len(group) < 3 or len(rest) < 3:
        out["testable"] = False
        out["verdict"] = (
            f"Not testable: {len(group)} trades match and {len(rest)} don't. "
            "Below 3 per side there is no variance to estimate — this is an "
            "anecdote, not a hypothesis test. Keep logging."
        )
        if group:
            out["group_mean"] = sum(group) / len(group)
        return out

    w = ols.welch_test(group, rest, conf=conf)
    out["testable"] = True
    out["welch"] = w
    pct = 100.0
    ci = f"[{w['ci_low']*pct:+.1f}pp, {w['ci_high']*pct:+.1f}pp]"
    if w["spans_zero"]:
        out["verdict"] = (
            f"Consistent with luck. Matching trades averaged "
            f"{w['mean_a']*pct:+.1f}pp alpha vs {w['mean_b']*pct:+.1f}pp for "
            f"the rest, but the {int(conf*100)}% interval on the difference "
            f"is {ci} — it spans zero, so with n={w['n_a']} vs n={w['n_b']} "
            "this data cannot distinguish the belief from noise. Not "
            "disproven; not supported."
        )
    else:
        direction = "OUTPERFORMED" if w["diff"] > 0 else "UNDERPERFORMED"
        out["verdict"] = (
            f"Supported (with the usual caveats): matching trades "
            f"{direction} the rest by {w['diff']*pct:+.1f}pp alpha, "
            f"{int(conf*100)}% CI {ci} (n={w['n_a']} vs n={w['n_b']}, "
            f"p={w['p']:.3f}). At this sample size treat it as a pattern "
            "worth watching, not a law — and remember you chose this "
            "hypothesis after seeing some of these trades."
        )
    return out


# ---------------------------------------------------------------------------
# Conviction calibration, now with intervals (the Phase 3 chart, grown up)
# ---------------------------------------------------------------------------

def conviction_calibration_ci(rows: list[dict], conf: float = 0.95) -> list[dict]:
    """Mean alpha per conviction bucket WITH a t-interval. Buckets under
    n=3 still appear (hiding data is its own lie) but carry ci=None and
    must be drawn without error bars."""
    buckets: dict[int, list[float]] = {}
    for r in rows:
        if r["conviction"] is None:
            continue
        buckets.setdefault(int(r["conviction"]), []).append(r["alpha"])
    out = []
    for conv in sorted(buckets):
        xs = buckets[conv]
        ci = ols.mean_ci(xs, conf=conf)
        out.append({
            "conviction": conv,
            "n": len(xs),
            "mean_alpha": sum(xs) / len(xs),
            "ci_low": ci["ci_low"] if ci else None,
            "ci_high": ci["ci_high"] if ci else None,
        })
    return out
