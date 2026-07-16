"""Phase 5 — Fama-French factor loadings for closed trades.

LESSON 1 — WHY FACTORS AT ALL
-----------------------------
Phase 3 graded every closed trade against SPY over the identical window:
"did this beat the boring default?" But beating SPY has two very different
causes, and alpha-vs-SPY can't tell them apart:

  1. You RENTED a style that happened to run — small caps ripped, or value
     ripped, and your ticker was along for the ride. Any index fund with
     that tilt would have done the same.
  2. Your specific pick did something its style peers didn't.

The Fama-French 3-factor model separates them. Each day's excess return
(return minus the risk-free rate) is regressed on three portfolio spreads:

    r - rf  =  a  +  b_mkt*(Mkt-RF)  +  b_smb*SMB  +  b_hml*HML  +  noise

  Mkt-RF : the whole market minus T-bills — plain market exposure
  SMB    : Small Minus Big — the return gap between small and large caps
  HML    : High Minus Low — value (high book/market) minus growth

The betas are the exposures you rented; the INTERCEPT `a` is what's left
after the renting is accounted for — the only part of the trade that is
plausibly stock-picking. A trade can beat SPY by +10pp and still have a
factor alpha of ~zero: that's the model telling you an ETF tilt would
have done the job with less single-name risk.

LESSON 2 — WHY THIS IS AN EXTENSION OF THE PHASE 3 MACHINERY
------------------------------------------------------------
Phase 3's window_return() compares two prices. This module compares two
DAILY SERIES over the same window, because factor exposures only reveal
themselves in the day-to-day covariance — a start-to-end return is one
observation, and you can't regress on one observation. The unit of
observation is a closure (same as the buy scorecard); the regression
engine is Phase 4's hand-rolled ols.fit, unchanged. New phase, old parts.

LESSON 3 — THE DATA SOURCE, AND ITS QUIRKS
------------------------------------------
Ken French (Fama's co-author) publishes factor series at Dartmouth, free,
updated with a LAG of weeks. The file is a zip holding a crusty academic
CSV: preamble prose, a header, YYYYMMDD dates, values in PERCENT, and a
copyright footer. Parsing it by hand (below) is a rite of passage — and
the parser converts percents to decimals at the door, because every other
return in this database is a decimal.

The lag matters: recently closed trades have no factor coverage yet.
Those windows are EXCLUDED AND COUNTED, never silently dropped and never
extrapolated (design rules #1 and #2).

Network touches ONLY refresh_factors(), mirroring marketdata.py: a failed
fetch degrades to "cache is stale," analysis reads the ff_factors table.
"""

from __future__ import annotations
import sqlite3
from datetime import date, timedelta

from . import ols

FRENCH_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
              "ftp/F-F_Research_Data_Factors_daily_CSV.zip")

# A daily factor regression estimates 4 coefficients. ols.py would allow
# n=14 (its 10-residual-df guardrail), but daily return noise is brutal:
# below ~30 trading days the betas bounce around so much they'd be
# decoration. Refuse — a loading we can't estimate is better absent.
MIN_OBS = 30

# A return computed between two cached prices more than this many calendar
# days apart spans multiple trading days, while the factor row for the end
# date covers only one. Misaligned pair -> dropped and counted. 5 days
# tolerates any weekend + holiday cluster; real gaps mean missing cache.
MAX_GAP_DAYS = 5


# ---------------------------------------------------------------------------
# Fetch & parse (the only network code in Phase 5)
# ---------------------------------------------------------------------------

def _download_zip(url: str = FRENCH_URL, timeout: int = 30) -> bytes:
    """Isolated so tests can stub it — same trick as marketdata._yf()."""
    from urllib.request import urlopen
    with urlopen(url, timeout=timeout) as resp:
        return resp.read()


def parse_french_csv(text: str) -> list[tuple[str, float, float, float, float]]:
    """The crusty-CSV parser: (iso_date, mkt_rf, smb, hml, rf) in DECIMALS.

    Format quirks handled explicitly rather than by luck:
      * preamble prose and blank lines before the header -> skipped
        (a data row is any line whose first field is an 8-digit number)
      * a 'Copyright' footer and sometimes ANNUAL summary rows (4-digit
        years) after the daily block -> both fail the 8-digit test
      * values are percents -> divided by 100 here, at the door
      * -99.99 / -999 are the library's missing-value markers -> row
        skipped (a fabricated 'factor return' of -99.99% would poison
        every regression that touched it)
    """
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5 or not (len(parts[0]) == 8 and parts[0].isdigit()):
            continue
        try:
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if any(abs(v) > 90.0 for v in vals):   # missing-value markers
            continue
        d = parts[0]
        iso = f"{d[0:4]}-{d[4:6]}-{d[6:8]}"
        out.append((iso, vals[0] / 100.0, vals[1] / 100.0,
                    vals[2] / 100.0, vals[3] / 100.0))
    return out


def refresh_factors(con: sqlite3.Connection) -> dict:
    """Download the daily 3-factor file into ff_factors. Best-effort:
    returns a report dict, never raises on network failure (the UI shows
    what happened; analysis keeps reading whatever cache exists)."""
    import io
    import zipfile
    try:
        raw = _download_zip()
        zf = zipfile.ZipFile(io.BytesIO(raw))
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        text = zf.read(name).decode("latin-1")
    except Exception as e:
        return {"rows": 0, "error": f"fetch failed: {e}"}
    rows = parse_french_csv(text)
    if not rows:
        return {"rows": 0, "error": "file downloaded but no rows parsed — "
                                    "format may have changed; parser needs a look"}
    con.executemany(
        """INSERT OR REPLACE INTO ff_factors (on_date, mkt_rf, smb, hml, rf)
           VALUES (?,?,?,?,?)""", rows)
    con.commit()
    return {"rows": len(rows), "start": rows[0][0], "end": rows[-1][0],
            "error": None}


def factor_coverage(con: sqlite3.Connection) -> dict | None:
    r = con.execute(
        "SELECT MIN(on_date) lo, MAX(on_date) hi, COUNT(*) n FROM ff_factors"
    ).fetchone()
    return {"start": r["lo"], "end": r["hi"], "n": r["n"]} if r["n"] else None


# ---------------------------------------------------------------------------
# Series alignment (cache-only from here down)
# ---------------------------------------------------------------------------

def _aligned_series(con: sqlite3.Connection, ticker: str,
                    start: str, end: str) -> dict:
    """Daily EXCESS returns for `ticker` aligned to factor rows over
    [start, end].

    Alignment logic, spelled out because it's where factor code usually
    lies by accident: a Friday->Monday price return spans 3 calendar days,
    but Monday's factor return is ALSO Friday-close-to-Monday-close — both
    series step trading day to trading day, so weekends align for free
    PROVIDED the price cache has every trading day. When it doesn't, the
    price return spans several trading days while the factor row covers
    one; that pair is misaligned and gets dropped AND counted.
    """
    px = con.execute(
        """SELECT on_date, adj_close FROM prices
           WHERE ticker=? AND on_date>=? AND on_date<=?
             AND adj_close IS NOT NULL ORDER BY on_date""",
        (ticker, start, end)).fetchall()
    ff = {r["on_date"]: r for r in con.execute(
        """SELECT on_date, mkt_rf, smb, hml, rf FROM ff_factors
           WHERE on_date>=? AND on_date<=?""", (start, end))}

    out = {"dates": [], "excess": [], "X": [],
           "n_price_rows": len(px), "n_factor_rows": len(ff),
           "dropped_gap": 0, "dropped_no_factor": 0}
    for prev, curr in zip(px, px[1:]):
        gap = (date.fromisoformat(curr["on_date"])
               - date.fromisoformat(prev["on_date"])).days
        if gap > MAX_GAP_DAYS:
            out["dropped_gap"] += 1
            continue
        f = ff.get(curr["on_date"])
        if f is None:
            out["dropped_no_factor"] += 1
            continue
        r = curr["adj_close"] / prev["adj_close"] - 1.0
        out["dates"].append(curr["on_date"])
        out["excess"].append(r - f["rf"])
        out["X"].append([f["mkt_rf"], f["smb"], f["hml"]])
    return out


# ---------------------------------------------------------------------------
# Loadings per closure
# ---------------------------------------------------------------------------

TRADING_DAYS = 252   # the annualization convention for daily figures


def closure_loadings(con: sqlite3.Connection) -> dict:
    """One factor regression per known-basis, real closure.

    Returns {"rows": [...], "excluded": {reason: count}, "factors_end": ...}.
    Each row carries betas WITH their robust CIs (the interval is the
    answer, per design rule #6) and the intercept both as a daily figure
    and annualized (x252) — the annualized number is the one a human can
    feel, the daily one is what the regression actually estimated.
    """
    cov = factor_coverage(con)
    excluded = {"unknown_basis": 0, "no_price_coverage": 0,
                "no_factor_coverage": 0, "window_too_short": 0,
                "fit_refused": 0}
    rows: list[dict] = []
    q = con.execute(
        """SELECT l.ticker, l.opened_on, sd.decided_on AS closed_on,
                  l.cost_basis, l.is_baseline, c.qty
             FROM closures c
             JOIN lots l       ON l.id = c.lot_id
             JOIN decisions sd ON sd.id = c.sell_decision_id
            WHERE sd.is_real = 1
            ORDER BY l.opened_on, c.id""").fetchall()

    for r in q:
        if r["is_baseline"] or r["cost_basis"] is None:
            excluded["unknown_basis"] += 1
            continue
        s = _aligned_series(con, r["ticker"], r["opened_on"], r["closed_on"])
        if s["n_price_rows"] < 2:
            excluded["no_price_coverage"] += 1
            continue
        if s["n_factor_rows"] == 0:
            excluded["no_factor_coverage"] += 1
            continue
        if len(s["excess"]) < MIN_OBS:
            excluded["window_too_short"] += 1
            continue
        try:
            fit = ols.fit(s["X"], s["excess"],
                          names=["mkt_rf", "smb", "hml"])
        except ols.OLSError:
            # e.g. a window where two factors moved in lockstep — rare,
            # but refusing beats reporting unidentifiable betas
            excluded["fit_refused"] += 1
            continue
        by = {c["name"]: c for c in fit["coef"]}
        a = by["intercept"]
        rows.append({
            "ticker": r["ticker"],
            "opened_on": r["opened_on"],
            "closed_on": r["closed_on"],
            "n_days": fit["n"],
            "r2": fit["r2"],
            # annualized selection alpha, interval included
            "alpha_daily": a["beta"],
            "alpha_annual": a["beta"] * TRADING_DAYS,
            "alpha_annual_ci_low": a["ci_low"] * TRADING_DAYS,
            "alpha_annual_ci_high": a["ci_high"] * TRADING_DAYS,
            "alpha_spans_zero": a["spans_zero"],
            "coef": fit["coef"],
            "dropped_gap": s["dropped_gap"],
            "dropped_no_factor": s["dropped_no_factor"],
            **{f"beta_{k}": by[k]["beta"] for k in ("mkt_rf", "smb", "hml")},
            **{f"beta_{k}_spans_zero": by[k]["spans_zero"]
               for k in ("mkt_rf", "smb", "hml")},
        })
    return {"rows": rows, "excluded": excluded,
            "factors_end": cov["end"] if cov else None}
