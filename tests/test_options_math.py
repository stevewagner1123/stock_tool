"""Phase 6 math proven three ways, per the repo's testing doctrine:
against TEXTBOOK values (Hull's worked example), against ARITHMETIC
(finite-difference bumps confirm each Greek is really the derivative it
claims to be), and against an INDEPENDENT LIBRARY (py_vollib) — the same
build-then-verify pattern as Phase 4's OLS vs statsmodels.
"""

import math

import pytest

from stocktool import options_math as OM

# Hull, "Options, Futures and Other Derivatives", worked example:
# S=42, K=40, r=10%, sigma=20%, T=0.5y -> call 4.76, put 0.81.
HULL = dict(spot=42.0, strike=40.0, t_years=0.5, sigma=0.20, r=0.10)


# ------------------------------------------------- the normal CDF --------

def test_norm_cdf_matches_stdlib_everywhere():
    """The hand-rolled erf/CDF must agree with math.erf to double
    precision across the whole practical range — including the series/
    continued-fraction crossover at |x|=2, the classic seam bug."""
    for i in range(-800, 801):
        x = i / 100.0
        assert OM.erf(x) == pytest.approx(math.erf(x), abs=2e-15)
        assert OM.norm_cdf(x) == pytest.approx(
            0.5 * math.erfc(-x / math.sqrt(2)), abs=2e-15)


def test_norm_cdf_deep_tail_keeps_relative_precision():
    """N(-8) ~ 6e-16. Computing it as 1-erf(...) would cancel to zero;
    the erfc continued fraction keeps ~15 significant digits. RELATIVE
    error is the honest metric out here — absolute error of a number
    this small is trivially 'good'."""
    for x in (3.0, 5.0, 8.0):
        ours, ref = OM.norm_cdf(-x), 0.5 * math.erfc(x / math.sqrt(2))
        assert ours == pytest.approx(ref, rel=1e-12)


# ------------------------------------------------- pricing ---------------

def test_hull_textbook_values():
    assert OM.bs_price(opt_type="CALL", **HULL) == pytest.approx(4.759422,
                                                                 abs=1e-6)
    assert OM.bs_price(opt_type="PUT", **HULL) == pytest.approx(0.808599,
                                                                abs=1e-6)


def test_put_call_parity_across_grid():
    """call - put = S e^{-qT} - K e^{-rT}: not an approximation, an
    identity — any violation is a bug in one of the two branches."""
    for spot in (80.0, 100.0, 123.4):
        for sigma in (0.1, 0.4, 1.2):
            for r, q in ((0.0, 0.0), (0.05, 0.0), (0.03, 0.02)):
                c = OM.bs_price(spot, 100.0, 0.7, sigma, "CALL", r, q)
                p = OM.bs_price(spot, 100.0, 0.7, sigma, "PUT", r, q)
                lhs = c - p
                rhs = (spot * math.exp(-q * 0.7)
                       - 100.0 * math.exp(-0.7 * r))
                assert lhs == pytest.approx(rhs, abs=1e-10)


def test_degenerate_corners_are_intrinsic():
    # T=0: option is worth exactly its intrinsic value
    assert OM.bs_price(110, 100, 0.0, 0.3, "CALL") == pytest.approx(10.0)
    assert OM.bs_price(110, 100, 0.0, 0.3, "PUT") == 0.0
    # sigma=0 with r>0: deterministic stock, discounted forward intrinsic
    v = OM.bs_price(100, 100, 1.0, 0.0, "CALL", r=0.05)
    assert v == pytest.approx(math.exp(-0.05)
                              * (100 * math.exp(0.05) - 100))


def test_garbage_inputs_refused():
    with pytest.raises(OM.OptionMathError):
        OM.bs_price(100, 100, 0.5, 0.2, "STRADDLE")
    with pytest.raises(OM.OptionMathError):
        OM.bs_price(-5, 100, 0.5, 0.2, "CALL")
    with pytest.raises(OM.OptionMathError):
        OM.bs_price(100, 100, -0.1, 0.2, "CALL")
    with pytest.raises(OM.OptionMathError):
        OM.bs_price(100, 100, 0.1, -0.2, "CALL")


# ------------------------------------------------- Greeks ----------------

def _fd(f, x: float, h: float = 1e-5) -> float:
    """Central finite difference — the arithmetic check on the calculus."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


@pytest.mark.parametrize("ot", ["CALL", "PUT"])
def test_greeks_are_the_derivatives_they_claim(ot):
    S, K, T, sig, r, q = 100.0, 95.0, 0.4, 0.30, 0.02, 0.01
    g = OM.greeks(S, K, T, sig, ot, r, q)
    assert g["delta"] == pytest.approx(
        _fd(lambda s: OM.bs_price(s, K, T, sig, ot, r, q), S), abs=1e-7)
    assert g["gamma"] == pytest.approx(
        _fd(lambda s: OM.greeks(s, K, T, sig, ot, r, q)["delta"], S),
        abs=1e-7)
    assert g["vega"] == pytest.approx(
        _fd(lambda v: OM.bs_price(S, K, T, v, ot, r, q), sig), abs=1e-7)
    # theta is decay per unit of PASSING time = -dV/dT_remaining
    assert g["theta"] == pytest.approx(
        -_fd(lambda t: OM.bs_price(S, K, t, sig, ot, r, q), T), abs=1e-7)
    assert g["rho"] == pytest.approx(
        _fd(lambda rr: OM.bs_price(S, K, T, sig, ot, rr, q), r), abs=1e-7)


def test_gamma_and_vega_identical_for_call_and_put():
    """Both are second-order sensitivities of the SAME terminal
    distribution — put-call parity forces them equal."""
    c = OM.greeks(100, 90, 0.3, 0.25, "CALL", 0.03, 0.01)
    p = OM.greeks(100, 90, 0.3, 0.25, "PUT", 0.03, 0.01)
    assert c["gamma"] == pytest.approx(p["gamma"], abs=1e-12)
    assert c["vega"] == pytest.approx(p["vega"], abs=1e-12)


def test_delta_parity_and_bounds():
    """delta_call - delta_put = e^{-qT} (differentiate put-call parity);
    call delta lives in (0, e^{-qT}), put delta in (-e^{-qT}, 0)."""
    q, T = 0.02, 0.6
    for K in (70.0, 100.0, 140.0):
        dc = OM.greeks(100, K, T, 0.35, "CALL", 0.04, q)["delta"]
        dp = OM.greeks(100, K, T, 0.35, "PUT", 0.04, q)["delta"]
        assert dc - dp == pytest.approx(math.exp(-q * T), abs=1e-12)
        assert 0.0 < dc < math.exp(-q * T)
        assert -math.exp(-q * T) < dp < 0.0


def test_atm_theta_is_negative():
    """An ATM option is all time value; the clock only takes."""
    for ot in ("CALL", "PUT"):
        assert OM.greeks(100, 100, 0.25, 0.3, ot, 0.02)["theta"] < 0


def test_greeks_refuse_expiry_and_zero_vol():
    with pytest.raises(OM.OptionMathError):
        OM.greeks(100, 100, 0.0, 0.3, "CALL")
    with pytest.raises(OM.OptionMathError):
        OM.greeks(100, 100, 0.5, 0.0, "CALL")


# ------------------------------------------------- implied vol -----------

def test_iv_round_trips_the_price():
    """price(sigma) then solve back.

    Tolerance note (a conditioning lesson, not a shrug): near the money
    an option's price is rich in vol information and Newton pins sigma to
    1e-8. Deep ITM at low vol the price is intrinsic plus a whisper —
    vega ~1e-8 on a $20 price — so double-precision noise in the price
    alone moves the recovered sigma by ~1e-6. No solver beats that floor;
    the grid tolerance reflects it."""
    for sigma in (0.08, 0.30, 0.95):
        for K in (80.0, 100.0, 125.0):
            for ot in ("CALL", "PUT"):
                px = OM.bs_price(100.0, K, 0.19, sigma, ot, 0.03, 0.01)
                iv = OM.implied_vol(px, 100.0, K, 0.19, ot, 0.03, 0.01)
                assert iv == pytest.approx(sigma, abs=1e-5)
    # where the information lives (ATM), demand real precision
    px = OM.bs_price(100.0, 100.0, 0.19, 0.30, "CALL", 0.03, 0.01)
    iv = OM.implied_vol(px, 100.0, 100.0, 0.19, "CALL", 0.03, 0.01)
    assert iv == pytest.approx(0.30, abs=1e-8)


def test_iv_refuses_arbitrage_prices():
    """No sigma explains a price outside the no-arbitrage band, so the
    answer is None, not a number — a junk quote must LOOK like a junk
    quote downstream."""
    # below intrinsic (S-K = 20, offered at 19)
    assert OM.implied_vol(19.0, 120.0, 100.0, 0.5, "CALL") is None
    # above the sigma->infinity ceiling (call can't exceed spot)
    assert OM.implied_vol(101.0, 100.0, 100.0, 0.5, "CALL") is None
    # nothing to solve at expiry
    assert OM.implied_vol(5.0, 100.0, 100.0, 0.0, "CALL") is None
    # exactly intrinsic with no time value -> vol of zero, legitimately
    floor = OM.bs_price(120.0, 100.0, 0.5, 0.0, "CALL")
    assert OM.implied_vol(floor, 120.0, 100.0, 0.5, "CALL") == 0.0


# ------------------------------------------------- expected move ---------

def test_expected_move_hand_computed():
    # 100 * 0.50 * sqrt(30/365) — checkable on a envelope
    assert OM.expected_move(100.0, 0.50, 30) == pytest.approx(
        100.0 * 0.50 * math.sqrt(30.0 / 365.0))
    assert OM.expected_move(100.0, 0.50, 0) == 0.0
    with pytest.raises(OM.OptionMathError):
        OM.expected_move(-1.0, 0.5, 30)


def test_straddle_is_about_08_of_expected_move():
    """The trader's 0.8 rule is sqrt(2/pi) in disguise: BS-price an ATM
    straddle and it lands within ~1% of 0.7979 * S * sigma * sqrt(T)."""
    S, sigma, days = 100.0, 0.30, 30
    T = days / 365.0
    straddle = (OM.bs_price(S, S, T, sigma, "CALL")
                + OM.bs_price(S, S, T, sigma, "PUT"))
    em = OM.expected_move(S, sigma, days)
    assert straddle == pytest.approx(math.sqrt(2.0 / math.pi) * em, rel=0.01)
    assert OM.straddle_expected_move(straddle, S) == straddle


# ------------------------------------------------- vs py_vollib ----------

pv = pytest.importorskip(
    "py_vollib.black_scholes_merton",
    reason="py_vollib not installed (tests-only dependency)")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_prices_match_py_vollib():
    from py_vollib.black_scholes_merton import black_scholes_merton
    for S in (80.0, 100.0, 130.0):
        for sigma in (0.15, 0.45):
            for r, q in ((0.0, 0.0), (0.05, 0.02)):
                for ot, flag in (("CALL", "c"), ("PUT", "p")):
                    ours = OM.bs_price(S, 100.0, 0.37, sigma, ot, r, q)
                    ref = black_scholes_merton(flag, S, 100.0, 0.37, r,
                                               sigma, q)
                    assert ours == pytest.approx(ref, abs=1e-9)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_greeks_match_py_vollib():
    """py_vollib reports trader-convention units (theta/day, vega and rho
    per point); ours are raw derivatives — the conversion IS the check
    that we know what our own units mean."""
    from py_vollib.black_scholes_merton.greeks import analytical as G
    S, K, T, sig, r, q = 100.0, 105.0, 0.37, 0.28, 0.04, 0.01
    for ot, flag in (("CALL", "c"), ("PUT", "p")):
        ours = OM.greeks(S, K, T, sig, ot, r, q)
        assert ours["delta"] == pytest.approx(
            G.delta(flag, S, K, T, r, sig, q), abs=1e-9)
        assert ours["gamma"] == pytest.approx(
            G.gamma(flag, S, K, T, r, sig, q), abs=1e-9)
        assert ours["vega"] / 100.0 == pytest.approx(
            G.vega(flag, S, K, T, r, sig, q), abs=1e-9)
        assert ours["theta"] / 365.0 == pytest.approx(
            G.theta(flag, S, K, T, r, sig, q), abs=1e-6)
        assert ours["rho"] / 100.0 == pytest.approx(
            G.rho(flag, S, K, T, r, sig, q), abs=1e-9)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_implied_vol_matches_py_vollib():
    from py_vollib.black_scholes_merton.implied_volatility import (
        implied_volatility)
    S, K, T, r, q = 100.0, 92.0, 0.21, 0.03, 0.0
    px = OM.bs_price(S, K, T, 0.4142, "PUT", r, q)
    ours = OM.implied_vol(px, S, K, T, "PUT", r, q)
    ref = implied_volatility(px, S, K, T, r, q, "p")
    assert ours == pytest.approx(ref, abs=1e-8)
