"""Phase 5 — the screener: interrogating your own history BEFORE a trade.

WHAT THIS IS (AND POINTEDLY IS NOT)
-----------------------------------
Input: a candidate trade — ticker, your planned conviction, and today's
market context (momentum, VIX, distance off the 52-week high) fetched the
same way a decision-time snapshot would be. Output: what YOUR OWN past
decisions with a similar profile went on to do, stated as
"decisions with this profile historically ran +X% vs SPY (n=…, interval …)".

It is a mirror, not a forecast, and NEVER a recommendation. The n is
small, the intervals are wide, and the history is one person's. The
engine returns numbers with their uncertainty attached; any sentence
shaped like advice is a bug.

THE HARD RULE (Phase 4's flag, promoted)
----------------------------------------
Phase 4 let `days_held` into regressions with a ⚠ hindsight label,
because self-diagnosis ("do my longer holds do better?") is legitimate.
A screener is different: it runs BEFORE the trade, so a feature not
knowable at entry is not merely misleading here — it is unusable, and
code that accepted one would be quietly lying about what it knows.
`profile()` therefore raises OLSError on any feature whose catalog entry
says at_entry=False. The catalog (hypotheses.FEATURES) stays the single
source of truth; this module just stops treating the flag as a warning.

LESSON — TWO INTERVALS, TWO QUESTIONS
-------------------------------------
The regression prediction x'b comes with two honest intervals:

  * MEAN interval:  se² = x' Cov(b) x   — "where is the AVERAGE alpha of
    trades with this profile?" Uncertainty about the fitted line itself.
    This is the interval for judging whether the profile has an edge.
  * SINGLE-TRADE interval: se² = x' Cov(b) x + s²  — adds the residual
    variance, because an individual trade scatters around the line. This
    is the interval for "where might THIS trade land," and it is always
    much wider. Staring at the narrow one while making a single trade is
    the classic misread; we return both, labeled.

(Technical footnote, worth knowing: Cov(b) here is HC1-robust while s²
is the classical residual variance — mixing them is the standard
pragmatic choice, and at our n the mix is not the dominant error.)

COMPARABLES — THE NON-PARAMETRIC SECOND OPINION
-----------------------------------------------
A regression assumes alpha moves LINEARLY with each feature. The k
nearest historical trades (standardized Euclidean distance in feature
space) assume nothing — just "what happened last time I stood roughly
here?" When the two views disagree, believe neither and look at the
rows. Feature scales differ wildly (conviction 1–5, momentum ±0.5), so
distances are computed on z-scores; a feature with zero variance in
history carries no distance information and is skipped with a note.
"""

from __future__ import annotations
import math
import sqlite3

from . import ols
from .hypotheses import FEATURES, build_dataset, run_regression

# The features a screener is ALLOWED to use — derived, not duplicated,
# so a new catalog entry is automatically classified.
SCREEN_FEATURES = [k for k, v in FEATURES.items() if v["at_entry"]]

DEFAULT_FEATURES = ["conviction", "mom_90d"]
N_COMPARABLES = 10


def candidate_from_snapshot(snap: dict, conviction: int | None,
                            position_size: float | None = None) -> dict:
    """Shape a live marketdata.compute_snapshot() dict + planned inputs
    into a candidate feature row. Missing context stays None — refusal
    happens downstream, by name, never by imputation."""
    return {
        "conviction": conviction,
        "position_size": position_size,
        "vix": snap.get("vix_close"),
        "mom_30d": snap.get("mom_30d"),
        "mom_90d": snap.get("mom_90d"),
        "pct_off_52w_high": snap.get("pct_off_52w_high"),
    }


def profile(con: sqlite3.Connection, candidate: dict,
            features: list[str] | None = None, conf: float = 0.95) -> dict:
    """The headline call: candidate profile -> historical alpha estimate.

    Raises OLSError (refusal, not degradation) when:
      * a requested feature is hindsight-only            (the hard rule)
      * the candidate is missing a requested feature     (no imputation)
      * the underlying regression would be dishonest     (ols.py guards)
    """
    features = list(features or DEFAULT_FEATURES)

    hindsight = [f for f in features if f in FEATURES
                 and not FEATURES[f]["at_entry"]]
    if hindsight:
        raise ols.OLSError(
            f"screener refused: feature(s) not knowable at entry: "
            f"{', '.join(hindsight)}. Phase 4 flagged these ⚠ for "
            "self-diagnosis; a screener runs before the trade, so here "
            "the flag is a wall, not a warning."
        )
    missing = [f for f in features if candidate.get(f) is None]
    if missing:
        raise ols.OLSError(
            f"screener refused: candidate has no value for "
            f"{', '.join(missing)}. Fetch context again or drop the "
            "feature — inventing a number would poison the answer."
        )

    ds = build_dataset(con)
    reg = run_regression(ds["rows"], features, conf=conf)  # may raise, good

    # ---- point estimate and its two intervals ----
    x = [1.0] + [float(candidate[f]) for f in features]   # intercept first
    beta = [c["beta"] for c in reg["coef"]]
    pred = sum(b * v for b, v in zip(beta, x))

    cov = reg["cov_robust"]
    p = len(x)
    var_mean = sum(x[a] * cov[a][b] * x[b]
                   for a in range(p) for b in range(p))
    var_mean = max(var_mean, 0.0)
    s2 = reg["rss"] / reg["dof"]                          # residual variance
    se_mean = math.sqrt(var_mean)
    se_single = math.sqrt(var_mean + s2)
    tcrit = reg["t_crit"]

    return {
        "features": features,
        "candidate": {f: candidate[f] for f in features},
        "pred_alpha": pred,
        "ci_mean": (pred - tcrit * se_mean, pred + tcrit * se_mean),
        "ci_single": (pred - tcrit * se_single, pred + tcrit * se_single),
        "se_mean": se_mean,
        "se_single": se_single,
        "n": reg["n"],
        "dropped_missing": reg["dropped_missing"],
        "excluded": ds["excluded"],
        "walk_forward": reg["walk_forward"],
        "regression": reg,
        "comparables": comparables(ds["rows"], candidate, features),
    }


def comparables(rows: list[dict], candidate: dict, features: list[str],
                k: int = N_COMPARABLES) -> dict:
    """The k most similar past trades, by z-scored distance in feature
    space, with the mean alpha of that neighborhood (CI refuses under
    n=3, as everywhere)."""
    usable = [r for r in rows
              if all(r.get(f) is not None for f in features)
              and r.get("alpha") is not None]
    skipped = len(rows) - len(usable)
    if not usable:
        return {"rows": [], "skipped_missing": skipped,
                "mean_ci": None, "zero_variance": features}

    # per-feature mean/sd over usable history, for the z-scores
    stats = {}
    zero_var = []
    for f in features:
        vals = [float(r[f]) for r in usable]
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 \
            if len(vals) > 1 else 0.0
        if sd == 0.0:
            zero_var.append(f)   # contributes nothing to distance
        stats[f] = (m, sd)

    def dist(r: dict) -> float:
        d2 = 0.0
        for f in features:
            m, sd = stats[f]
            if sd == 0.0:
                continue
            d2 += ((float(r[f]) - float(candidate[f])) / sd) ** 2
        return math.sqrt(d2)

    ranked = sorted(usable, key=dist)[:k]
    alphas = [r["alpha"] for r in ranked]
    return {
        "rows": [{**{key: r[key] for key in
                     ("ticker", "opened_on", "closed_on", "alpha")},
                  **{f: r[f] for f in features},
                  "distance": dist(r)} for r in ranked],
        "skipped_missing": skipped,
        "mean_ci": ols.mean_ci(alphas),   # None below n=3 — by design
        "zero_variance": zero_var,
    }
