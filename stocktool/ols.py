"""Ordinary Least Squares from first principles — the Phase 4 textbook chapter.

Everything here is a pure function: lists of numbers in, numbers out. No
numpy, no scipy, no database. tests/test_statistics.py proves every piece
against hand math AND against statsmodels (the library we only trust
after we can reproduce it).

LESSON 1 — WHAT OLS ACTUALLY IS
-------------------------------
You have n trades. For each, an outcome y (alpha vs SPY) and k features
x1..xk (conviction, VIX at entry, ...). OLS finds the weights b that make

    y_hat = b0 + b1*x1 + ... + bk*xk

minimize the sum of squared misses  sum (y - y_hat)^2.  Squaring is not
arbitrary: it makes the calculus solvable in closed form and it means one
huge miss hurts more than many tiny ones. Set the derivative to zero and
you get the NORMAL EQUATIONS:

    (X'X) b = X'y        =>       b = (X'X)^-1 X'y

where X is the n-by-(k+1) design matrix (a leading column of 1s carries
the intercept). That's the whole algorithm. Everything else in this file
is about how much to TRUST b.

LESSON 2 — WHY THE STANDARD ERROR IS THE REAL ANSWER
----------------------------------------------------
With ~30 trades, the coefficient you compute is one draw from a cloud of
coefficients you COULD have computed with slightly different luck. The
standard error estimates that cloud's width:

    classical: Var(b) = s^2 (X'X)^-1,  s^2 = RSS / (n - k - 1)

Classical SEs assume every trade's noise has the SAME variance
(homoskedasticity). Trade outcomes violate this badly — a 2-day trade
and a 2-year trade do not have equal-variance alphas. The fix is
HC1 "robust" (White) standard errors:

    Var(b) = (X'X)^-1 X' diag(e_i^2) X (X'X)^-1 * n/(n-k-1)

which lets each trade's own squared residual e_i^2 speak for its noise
level. We report robust SEs as the default and classical alongside; when
they disagree a lot, that disagreement is itself information.

LESSON 3 — THE t-DISTRIBUTION, BUILT NOT IMPORTED
-------------------------------------------------
b / se(b) follows a Student-t with n-k-1 degrees of freedom (fatter tails
than a normal because s^2 is itself estimated — double uncertainty). Its
CDF has no closed form; the standard route is the REGULARIZED INCOMPLETE
BETA FUNCTION I_x(a, b), computed with a continued fraction (Lentz's
algorithm, the same method inside every stats library). We build it here
so a p-value is never a magic number from a black box.

LESSON 4 — GUARDRAILS (refusal as a feature, continued)
-------------------------------------------------------
* At most MAX_FEATURES=4 regressors. Each coefficient costs a degree of
  freedom; with 30 rows and 10 features you can "explain" pure noise.
* Refuse to fit unless residual degrees of freedom >= MIN_RESID_DF=10.
* Refuse (loudly, naming the column) if X is collinear — a pivot near
  zero during elimination means two features carry the same information
  and their individual coefficients are meaningless.
* Confidence intervals are the primary output. A coefficient whose 95%
  CI spans zero has NOT been shown to matter, whatever its sign.
"""

from __future__ import annotations
import math

MAX_FEATURES = 4      # regressors, not counting the intercept
MIN_RESID_DF = 10     # n - k - 1 must be at least this
PIVOT_TOL = 1e-10     # smaller pivot during elimination => collinear


class OLSError(ValueError):
    """Raised when a fit would be dishonest rather than merely uncertain."""


# ===========================================================================
# Tiny linear algebra — written out so the normal equations aren't magic
# ===========================================================================

def _matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n, m, p = len(A), len(B), len(B[0])
    out = [[0.0] * p for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        for k in range(m):
            a = Ai[k]
            if a == 0.0:
                continue
            Bk = B[k]
            row = out[i]
            for j in range(p):
                row[j] += a * Bk[j]
    return out


def _transpose(A: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*A)]


def _solve_and_invert(M: list[list[float]], names: list[str]):
    """Gauss-Jordan with partial pivoting on the symmetric matrix X'X.

    Returns M^-1. If a pivot collapses toward zero the matrix is
    (numerically) singular: some column of X is a linear combination of
    the others. We refuse and NAME the offending column — 'your model is
    broken' is useless without 'here is where'.
    """
    n = len(M)
    # augment [M | I]
    aug = [list(M[i]) + [1.0 if j == i else 0.0 for j in range(n)]
           for i in range(n)]
    # scale reference for the tolerance: the biggest diagonal entry
    scale = max(abs(M[i][i]) for i in range(n)) or 1.0
    for col in range(n):
        # partial pivot: pick the largest remaining entry in this column
        piv_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv_row][col]) < PIVOT_TOL * scale:
            raise OLSError(
                f"Design matrix is collinear at column '{names[col]}' — "
                "it is (nearly) a linear combination of the other features. "
                "Drop one of the involved features; their separate "
                "coefficients are not identifiable."
            )
        aug[col], aug[piv_row] = aug[piv_row], aug[col]
        piv = aug[col][col]
        aug[col] = [v / piv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col]
                aug[r] = [rv - f * cv for rv, cv in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


# ===========================================================================
# The Student-t distribution, from scratch
# ===========================================================================

def _gammaln(x: float) -> float:
    """log Gamma(x) via the Lanczos approximation (g=7, n=9) — accurate to
    ~1e-13, the standard workhorse behind every betaln you've ever called."""
    g = 7.0
    c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
         771.32342877765313, -176.61502916214059, 12.507343278686905,
         -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
    if x < 0.5:
        # reflection formula keeps us on the well-behaved side
        return math.log(math.pi / math.sin(math.pi * x)) - _gammaln(1.0 - x)
    x -= 1.0
    a = c[0]
    t = x + g + 0.5
    for i in range(1, 9):
        a += c[i] / (x + i)
    return 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(a)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (modified Lentz method).
    Converges fast when x < (a+1)/(a+b+2); regularized_incomplete_beta
    arranges to always call it in that regime."""
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            return h
    raise OLSError("incomplete beta failed to converge (a or b too large)")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a,b) — the CDF machinery underneath t, F, and binomial tests."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = _gammaln(a + b) - _gammaln(a) - _gammaln(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    # symmetry: I_x(a,b) = 1 - I_{1-x}(b,a) — flip into the fast regime
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """P(T <= t) for Student-t with df degrees of freedom.
    Identity: P(|T| > t) = I_{df/(df+t^2)}(df/2, 1/2)."""
    if df <= 0:
        raise OLSError("degrees of freedom must be positive")
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    tail = 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_two_sided_p(t: float, df: float) -> float:
    """p-value for H0: coefficient = 0. 'If the true effect were zero, how
    often would luck alone produce a |t| this large?'"""
    return 2.0 * (1.0 - t_cdf(abs(t), df))


def t_ppf(p: float, df: float) -> float:
    """Inverse CDF by bisection — same never-diverges philosophy as Phase 3's
    XIRR. 60 halvings of [0, 1e6] pins the answer far beyond float precision
    we care about."""
    if not 0.0 < p < 1.0:
        raise OLSError("p must be in (0,1)")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1e6
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2.0


# ===========================================================================
# The fit
# ===========================================================================

def fit(X: list[list[float]], y: list[float], names: list[str],
        add_intercept: bool = True, conf: float = 0.95) -> dict:
    """OLS with classical AND HC1-robust standard errors.

    X: n rows of k feature values. names: k feature names.
    Returns a dict whose headline is `coef` — a list of per-coefficient
    dicts where the CONFIDENCE INTERVAL (robust) is the primary field.

    Raises OLSError instead of returning garbage when:
      * more than MAX_FEATURES regressors
      * residual degrees of freedom < MIN_RESID_DF
      * the design matrix is collinear
    """
    n = len(X)
    if n == 0 or len(y) != n:
        raise OLSError("X and y must be non-empty and the same length")
    k = len(X[0])
    if any(len(row) != k for row in X):
        raise OLSError("ragged design matrix")
    if len(names) != k:
        raise OLSError("names must match the number of feature columns")
    if k > MAX_FEATURES:
        raise OLSError(
            f"{k} features requested; the guardrail is {MAX_FEATURES}. "
            f"With only ~{n} trades, every extra coefficient is another "
            "chance to fit noise and call it insight."
        )

    if add_intercept:
        Xd = [[1.0] + list(row) for row in X]
        cnames = ["intercept"] + list(names)
    else:
        Xd = [list(row) for row in X]
        cnames = list(names)
    p = len(Xd[0])
    dof = n - p
    if dof < MIN_RESID_DF:
        raise OLSError(
            f"Only {n} usable rows for {p} coefficients leaves {dof} "
            f"residual degrees of freedom; the guardrail is {MIN_RESID_DF}. "
            "Close more trades or drop features — a model this thin can "
            "only flatter you."
        )

    Xt = _transpose(Xd)
    XtX = _matmul(Xt, Xd)
    Xty = _matmul(Xt, [[v] for v in y])
    XtX_inv = _solve_and_invert(XtX, cnames)
    beta = [row[0] for row in _matmul(XtX_inv, Xty)]

    yhat = [sum(b * x for b, x in zip(beta, row)) for row in Xd]
    resid = [yi - yh for yi, yh in zip(y, yhat)]
    rss = sum(e * e for e in resid)
    ybar = sum(y) / n
    tss = sum((yi - ybar) ** 2 for yi in y)
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    adj_r2 = (1.0 - (1.0 - r2) * (n - 1) / dof) if tss > 0 else float("nan")

    # classical: s^2 (X'X)^-1
    s2 = rss / dof
    se_classical = [math.sqrt(max(s2 * XtX_inv[j][j], 0.0)) for j in range(p)]

    # HC1 robust: (X'X)^-1 X' diag(e^2) X (X'X)^-1 * n/dof
    # 'meat' = X' diag(e^2) X, built row by row (each trade votes with its
    # own squared residual)
    meat = [[0.0] * p for _ in range(p)]
    for i in range(n):
        e2 = resid[i] * resid[i]
        row = Xd[i]
        for a in range(p):
            ra = row[a] * e2
            for b in range(p):
                meat[a][b] += ra * row[b]
    sandwich = _matmul(_matmul(XtX_inv, meat), XtX_inv)
    hc1 = n / dof
    # Keep the FULL robust covariance matrix, not just its diagonal: the
    # variance of a prediction x'b is x' Cov(b) x, and the off-diagonal
    # terms (how coefficient errors co-move) are not optional there.
    # se_robust below is just the square root of this matrix's diagonal.
    cov_robust = [[sandwich[a][b] * hc1 for b in range(p)] for a in range(p)]
    se_robust = [math.sqrt(max(cov_robust[j][j], 0.0)) for j in range(p)]

    tcrit = t_ppf(0.5 + conf / 2.0, dof)
    coef = []
    for j in range(p):
        b = beta[j]
        ser = se_robust[j]
        t = b / ser if ser > 0 else float("inf")
        coef.append({
            "name": cnames[j],
            "beta": b,
            "se_robust": ser,
            "se_classical": se_classical[j],
            "t": t,
            "p": t_two_sided_p(t, dof) if math.isfinite(t) else 0.0,
            "ci_low": b - tcrit * ser,
            "ci_high": b + tcrit * ser,
            "spans_zero": (b - tcrit * ser) <= 0.0 <= (b + tcrit * ser),
        })

    return {
        "coef": coef, "n": n, "k": p - (1 if add_intercept else 0),
        "dof": dof, "r2": r2, "adj_r2": adj_r2, "rss": rss,
        "residuals": resid, "fitted": yhat, "conf": conf, "t_crit": tcrit,
        "cov_robust": cov_robust,
    }


def predict(fit_result: dict, X: list[list[float]],
            add_intercept: bool = True) -> list[float]:
    beta = [c["beta"] for c in fit_result["coef"]]
    rows = ([[1.0] + list(r) for r in X] if add_intercept else X)
    return [sum(b * x for b, x in zip(beta, row)) for row in rows]


# ===========================================================================
# Welch's t-test — the hypothesis tab's engine
# ===========================================================================

def welch_test(a: list[float], b: list[float], conf: float = 0.95) -> dict:
    """Compare mean(a) - mean(b) WITHOUT assuming equal variances.

    Student's original test assumes both groups are equally noisy; your
    'high-conviction China trades' and 'everything else' almost certainly
    aren't. Welch's version estimates each group's variance separately and
    charges you degrees of freedom for the privilege (Welch–Satterthwaite).
    It is strictly the safer default — equal variances is a special case
    it handles fine.
    """
    na, nb = len(a), len(b)
    if na < 3 or nb < 3:
        raise OLSError(
            f"Groups of {na} and {nb}: need at least 3 per side to even "
            "estimate a variance. This isn't a test yet, it's an anecdote."
        )
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se2 = va / na + vb / nb
    if se2 == 0.0:
        raise OLSError("zero variance in both groups — degenerate data")
    se = math.sqrt(se2)
    # Welch–Satterthwaite effective degrees of freedom
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t = (ma - mb) / se
    tcrit = t_ppf(0.5 + conf / 2.0, df)
    diff = ma - mb
    return {
        "mean_a": ma, "mean_b": mb, "n_a": na, "n_b": nb,
        "diff": diff, "se": se, "df": df, "t": t,
        "p": t_two_sided_p(t, df),
        "ci_low": diff - tcrit * se, "ci_high": diff + tcrit * se,
        "spans_zero": (diff - tcrit * se) <= 0.0 <= (diff + tcrit * se),
    }


def mean_ci(xs: list[float], conf: float = 0.95) -> dict | None:
    """Mean with a t-based confidence interval; None below n=3 — a CI on
    two points is a line through both of them pretending to be inference."""
    n = len(xs)
    if n < 3:
        return None
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    se = math.sqrt(v / n)
    tcrit = t_ppf(0.5 + conf / 2.0, n - 1)
    return {"mean": m, "n": n, "se": se,
            "ci_low": m - tcrit * se, "ci_high": m + tcrit * se}
