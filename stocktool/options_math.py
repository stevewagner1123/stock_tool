"""Black-Scholes from first principles — the Phase 6 textbook chapter.

Everything here is a pure function: numbers in, numbers out. No database,
no network, no yfinance. tests/test_options_math.py proves every piece
against textbook values (Hull), against finite differences, and against
py_vollib — the library we only trust after we can reproduce it.

LESSON 1 — WHAT BLACK-SCHOLES ACTUALLY SAYS
-------------------------------------------
Assume the stock's price follows geometric Brownian motion: its LOG
returns are normally distributed with constant volatility sigma, and you
can trade continuously with no frictions. Then a European option has one
arbitrage-free price, because a portfolio of the stock and cash can be
continuously rebalanced to replicate the option exactly — no forecasting
involved. The formula that falls out:

    call = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)

Read N(d2) as (roughly) the risk-neutral probability the option finishes
in the money, and N(d1) as the same probability weighted by how much
stock you're holding when it does. "Risk-neutral" is the subtle part:
the formula prices as if the stock drifts at the risk-free rate, because
the hedge removes the real drift from the problem entirely — your opinion
of where the stock is going does not appear in the price.

LESSON 2 — THE ASSUMPTIONS, AND HOW THE REAL WORLD BREAKS EACH ONE
------------------------------------------------------------------
* LOG-NORMAL RETURNS: real returns have fat tails — crashes happen far
  more often than a normal distribution allows. The market knows this,
  which is why downside strikes carry higher IV (the "skew"/"smile").
* CONSTANT VOLATILITY: sigma is assumed one number for the option's whole
  life. In reality vol clusters and spikes; around earnings it's
  predictably elevated then crushed. The entire IV *term structure*
  (Phase 6's screener signal) exists because this assumption fails.
* NO EARLY EXERCISE: the formula prices EUROPEAN options. US equity
  options are American; early exercise mostly matters for deep-ITM puts
  and calls just before dividends. For the near-ATM, short-dated setups
  this module analyzes, the European price is a close, slightly-low bound.
* FRICTIONLESS HEDGING: no spreads, no gaps. Illiquid chains (wide
  bid-ask, zero volume) violate this badly — which is why optionsdata.py
  quality-filters quotes instead of feeding garbage IVs into anything.

So why learn a formula whose assumptions are all false? Because it's the
market's shared LANGUAGE: quotes are compared in implied vol, hedges are
sized in its Greeks, and every violation above is visible precisely AS a
deviation from Black-Scholes (smile, term structure, early-exercise
premium). You can't read the deviations without the baseline.

LESSON 3 — THE GREEKS ARE JUST DERIVATIVES
------------------------------------------
Each Greek is a partial derivative of price. Closed forms below; the
tests confirm each against a finite-difference bump of the price, so the
calculus is checked by arithmetic:

    delta = dV/dS      share-equivalent exposure (hedge ratio)
    gamma = d2V/dS2    how fast delta changes — risk of the hedge itself
    vega  = dV/dsigma  exposure to the vol assumption being wrong
    theta = dV/dT      time decay (reported per YEAR here; UI divides)
    rho   = dV/dr      rate sensitivity (small for short-dated equity opts)

LESSON 4 — THE NORMAL CDF, BUILT NOT IMPORTED
---------------------------------------------
N(x) needs erf, and Python's math.erf would work — but this repo builds
each distribution once before trusting a library (ols.py did Student-t
via the incomplete beta). Same tools, even: a Taylor series where it
converges fast, and a Lentz-method continued fraction in the tail —
literally the same algorithm family as ols._betacf. Tests pin it to
math.erf at ~1e-15.
"""

from __future__ import annotations
import math

# One year of calendar time is the unit for T, sigma, r, q and theta.
# Days-to-expiry arrive as calendar days; sqrt-of-time scaling uses 365.
DAYS_PER_YEAR = 365.0


class OptionMathError(ValueError):
    """Raised when a computation would be dishonest rather than uncertain
    (nonsense inputs, prices outside no-arbitrage bounds, etc.)."""


# ===========================================================================
# The standard normal distribution, from scratch
# ===========================================================================

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_pdf(x: float) -> float:
    """The bell curve itself: phi(x) = e^{-x^2/2} / sqrt(2*pi)."""
    return math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def _erf_series(x: float) -> float:
    """erf by Taylor series — erf(x) = 2/sqrt(pi) * sum over n of
    (-1)^n x^(2n+1) / (n! (2n+1)). Converges quickly for |x| <= 2:
    each term shrinks by ~x^2/n, so by n≈30 the terms are below 1e-17
    (double precision noise). Used only in that regime."""
    total, term = x, x
    x2 = x * x
    for n in range(1, 80):
        term *= -x2 / n
        contrib = term / (2 * n + 1)
        total += contrib
        if abs(contrib) < 1e-17 * abs(total):
            break
    return total * 2.0 / math.sqrt(math.pi)


def _erfc_cf(x: float) -> float:
    """erfc by continued fraction (x > 0), evaluated with the modified
    Lentz method — the same algorithm ols._betacf uses for the incomplete
    beta, because it's THE workhorse for tail functions:

        erfc(x) = e^{-x^2}/sqrt(pi) * 1/g,
        g = x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...))))

    (partial denominators all x; partial numerators a_n = n/2). The series
    above loses precision in the tail (cancellation: erf -> 1 and we need
    1 - erf); the continued fraction converges FASTER the deeper into the
    tail you go. Crossover handled by erf()/erfc() below.
    """
    MAXIT, EPS, FPMIN = 300, 1e-16, 1e-300
    # Modified Lentz on g: f_0 = b_0 = x, then per step
    # D <- 1/(b_n + a_n*D), C <- b_n + a_n/C, f <- f*C*D.
    f = x
    c = x
    d = 0.0
    for n in range(1, MAXIT + 1):
        a = n / 2.0
        d = x + a * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = x + a / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < EPS:
            break
    return math.exp(-x * x) / math.sqrt(math.pi) / f


def erf(x: float) -> float:
    """Error function: series near zero, continued fraction in the tails."""
    if x < 0.0:
        return -erf(-x)
    if x <= 2.0:
        return _erf_series(x)
    return 1.0 - _erfc_cf(x)


def erfc(x: float) -> float:
    """Complementary error function, precise in the tail (no 1-erf
    cancellation where it matters)."""
    if x < 0.0:
        return 2.0 - erfc(-x)
    if x <= 2.0:
        return 1.0 - _erf_series(x)
    return _erfc_cf(x)


def norm_cdf(x: float) -> float:
    """N(x) = P(Z <= x) = erfc(-x/sqrt(2)) / 2. Written via erfc so that
    deep-tail probabilities (N(-8) ~ 6e-16) survive instead of rounding
    to zero through cancellation."""
    return 0.5 * erfc(-x / _SQRT2)


# ===========================================================================
# Black-Scholes-Merton price
# ===========================================================================

def _validate(spot: float, strike: float, t_years: float, sigma: float,
              opt_type: str) -> str:
    ot = opt_type.upper()
    if ot not in ("CALL", "PUT"):
        raise OptionMathError(f"opt_type must be CALL or PUT, got {opt_type!r}")
    if spot <= 0 or strike <= 0:
        raise OptionMathError("spot and strike must be positive")
    if t_years < 0:
        raise OptionMathError("time to expiry cannot be negative")
    if sigma < 0:
        raise OptionMathError("volatility cannot be negative")
    return ot


def _d1_d2(spot: float, strike: float, t_years: float, sigma: float,
           r: float, q: float) -> tuple[float, float]:
    sig_sqrt_t = sigma * math.sqrt(t_years)
    d1 = ((math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t_years)
          / sig_sqrt_t)
    return d1, d1 - sig_sqrt_t


def bs_price(spot: float, strike: float, t_years: float, sigma: float,
             opt_type: str, r: float = 0.0, q: float = 0.0) -> float:
    """European option price under Black-Scholes-Merton.

    r = continuously-compounded risk-free rate, q = dividend yield; both
    default to 0 because for the sub-60-day setups this module studies the
    rate term moves the price by fractions of a cent — but they're real
    parameters, not omissions, and the tests exercise them.

    Degenerate corners are handled by ARITHMETIC, not special pleading:
      * T=0: the option IS its intrinsic value.
      * sigma=0: the stock is deterministic; the option is worth the
        discounted forward intrinsic (max(F-K,0) discounted back).
    """
    ot = _validate(spot, strike, t_years, sigma, opt_type)
    if t_years == 0.0 or sigma == 0.0:
        fwd = spot * math.exp((r - q) * t_years)   # forward at expiry
        intrinsic = max(fwd - strike, 0.0) if ot == "CALL" \
            else max(strike - fwd, 0.0)
        return math.exp(-r * t_years) * intrinsic
    d1, d2 = _d1_d2(spot, strike, t_years, sigma, r, q)
    if ot == "CALL":
        return (spot * math.exp(-q * t_years) * norm_cdf(d1)
                - strike * math.exp(-r * t_years) * norm_cdf(d2))
    return (strike * math.exp(-r * t_years) * norm_cdf(-d2)
            - spot * math.exp(-q * t_years) * norm_cdf(-d1))


# ===========================================================================
# The Greeks — closed-form derivatives of the price
# ===========================================================================

def greeks(spot: float, strike: float, t_years: float, sigma: float,
           opt_type: str, r: float = 0.0, q: float = 0.0) -> dict:
    """All five Greeks in one pass (they share d1/d2 — computing them
    separately would redo the same work five times).

    Units, chosen to match how each is USED:
      delta          per $1 of spot            (dimensionless, -1..1)
      gamma          delta change per $1 spot
      vega           per 1.00 of sigma — divide by 100 for the trader's
                     "per vol point" convention
      theta          per YEAR — divide by 365 for the "per day" the UI shows
      rho            per 1.00 of rate — /100 for "per 1% rate move"

    Refuses T=0 and sigma=0: at expiry the derivatives are step functions
    (gamma is a spike, delta a cliff) and a number there would be fiction.
    """
    ot = _validate(spot, strike, t_years, sigma, opt_type)
    if t_years <= 0.0 or sigma <= 0.0:
        raise OptionMathError(
            "Greeks are undefined at expiry / zero vol — the price surface "
            "has a kink there, not a slope.")
    sqrt_t = math.sqrt(t_years)
    d1, d2 = _d1_d2(spot, strike, t_years, sigma, r, q)
    disc_r = math.exp(-r * t_years)    # bond discount
    disc_q = math.exp(-q * t_years)    # dividend "leak" discount
    pdf_d1 = norm_pdf(d1)

    # gamma and vega are the same for calls and puts (both are second-order
    # /vol effects on the SAME lognormal terminal distribution)
    gamma = disc_q * pdf_d1 / (spot * sigma * sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t

    if ot == "CALL":
        delta = disc_q * norm_cdf(d1)
        theta = (-spot * disc_q * pdf_d1 * sigma / (2.0 * sqrt_t)
                 - r * strike * disc_r * norm_cdf(d2)
                 + q * spot * disc_q * norm_cdf(d1))
        rho = strike * t_years * disc_r * norm_cdf(d2)
    else:
        delta = -disc_q * norm_cdf(-d1)
        theta = (-spot * disc_q * pdf_d1 * sigma / (2.0 * sqrt_t)
                 + r * strike * disc_r * norm_cdf(-d2)
                 - q * spot * disc_q * norm_cdf(-d1))
        rho = -strike * t_years * disc_r * norm_cdf(-d2)

    return {"delta": delta, "gamma": gamma, "vega": vega,
            "theta": theta, "rho": rho, "d1": d1, "d2": d2}


# ===========================================================================
# Implied volatility — inverting the formula (the educational solver)
# ===========================================================================
# The live chain already carries Yahoo's solved IV; THIS solver exists so
# that number is never a black box. It's deliberately redundant — the
# point is to watch price -> vol inversion actually work.

def implied_vol(price: float, spot: float, strike: float, t_years: float,
                opt_type: str, r: float = 0.0, q: float = 0.0) -> float | None:
    """Solve bs_price(sigma) = price for sigma.

    METHOD — Newton-Raphson with a bisection safety net:
    vega = dPrice/dsigma is available in closed form, so Newton's update
    sigma -= (bs(sigma) - price)/vega converges quadratically (digits
    double per step) near the answer. But vega -> 0 for deep ITM/OTM
    options, where a Newton step can shoot off to nonsense — so any step
    that leaves the bracket falls back to bisecting it, which cannot
    diverge (same never-diverge philosophy as returns.xirr and ols.t_ppf).

    Returns None instead of a number when no vol can explain the price:
      * below intrinsic (arbitrage — no sigma >= 0 produces it)
      * above the spot/discounted-strike ceiling
      * T = 0 (any price is consistent with expiry; nothing to solve)
    A None here usually means a stale or junk quote — the caller should
    say that, not average it into anything.
    """
    ot = _validate(spot, strike, t_years, 0.0, opt_type)
    if price < 0:
        raise OptionMathError("option price cannot be negative")
    if t_years == 0.0:
        return None

    # No-arbitrage bounds: price must sit between the sigma=0 value and
    # the sigma->infinity limit (call -> S e^-qT; put -> K e^-rT).
    floor = bs_price(spot, strike, t_years, 0.0, ot, r, q)
    ceil = (spot * math.exp(-q * t_years) if ot == "CALL"
            else strike * math.exp(-r * t_years))
    if price < floor - 1e-12 or price > ceil + 1e-12:
        return None
    if price <= floor + 1e-12:
        return 0.0

    lo, hi = 1e-9, 5.0            # 500% vol ceiling: beyond this it's junk
    if bs_price(spot, strike, t_years, hi, ot, r, q) < price:
        return None               # even 500% vol can't reach this price
    sigma = 0.3                   # a plain-vanilla starting guess
    for _ in range(200):
        val = bs_price(spot, strike, t_years, sigma, ot, r, q)
        diff = val - price
        if diff == 0.0:
            return sigma
        # maintain the bracket for the fallback
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        v = greeks(spot, strike, t_years, sigma, ot, r, q)["vega"]
        if v > 1e-12:
            nxt = sigma - diff / v          # Newton step
            if not (lo < nxt < hi):
                nxt = 0.5 * (lo + hi)       # left the bracket -> bisect
        else:
            nxt = 0.5 * (lo + hi)           # flat vega -> bisect
        # Converge on SIGMA, not on the price residual: deep OTM the
        # price is ~1e-10 while vega is tiny, so a price tolerance would
        # declare victory with the vol still off in the 4th decimal.
        if abs(nxt - sigma) < 1e-12 * max(1.0, sigma):
            return nxt
        sigma = nxt
    return sigma                  # 200 iterations is far past convergence


# ===========================================================================
# Expected move — what the market is charging for the event
# ===========================================================================

def expected_move(spot: float, atm_iv: float, days: int) -> float:
    """The one-sigma expected move in DOLLARS over `days` calendar days:

        EM = S * IV * sqrt(days / 365)

    This is just the definition of annualized vol unwound: IV is the stdev
    of one year's log return, and independent-ish daily moves scale stdev
    by sqrt(time). "The market prices a +/-$12 move by Friday" is this
    number. It is a ONE-SIGMA band — the stock lands inside it only ~68%
    of the time if the market's vol guess is right; a close at 1.5x EM is
    unusual, not impossible.
    """
    if spot <= 0 or atm_iv < 0 or days < 0:
        raise OptionMathError("expected_move needs positive spot, "
                              "non-negative iv and days")
    return spot * atm_iv * math.sqrt(days / DAYS_PER_YEAR)


def straddle_expected_move(straddle_price: float, spot: float) -> float:
    """The trader's shortcut: the ATM straddle's PRICE is the market's
    expected absolute move in dollars — because that's literally what the
    buyer pays to be long the move in either direction.

    How it relates to the formula above (worth doing once by hand): under
    Black-Scholes an ATM call and put are each worth about
    0.4 * S * sigma * sqrt(T)  (expand N(d1)-N(d2) around d≈0), so

        straddle ≈ 0.8 * S * sigma * sqrt(T) ≈ 0.8 * expected_move

    The straddle quote is the mean |move|; expected_move is the stdev.
    For a normal distribution mean|X| = sqrt(2/pi) ≈ 0.798 of the stdev —
    the 0.8 isn't a fudge factor, it's sqrt(2/pi) wearing a costume.
    Returns the straddle price itself (a market quote, not a model)."""
    if straddle_price < 0 or spot <= 0:
        raise OptionMathError("straddle price must be >= 0, spot > 0")
    return straddle_price
