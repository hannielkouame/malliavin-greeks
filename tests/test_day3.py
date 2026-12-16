"""Day 3 checks: Merton jump-diffusion.

Run from the project folder:   python -m pytest tests -q
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import mgreeks
from closed_form import digital_bs, digital_merton

BS = dict(S0=100.0, K=100.0, r=0.03, sigma=0.20, T=1.0)
JUMPS = dict(lam=1.0, muJ=-0.10, delta=0.15)
M = {**BS, **JUMPS}


def test_merton_with_no_jumps_equals_black_scholes():
    bs, mer = digital_bs(**BS), digital_merton(**BS, lam=0.0, muJ=-0.1, delta=0.15)
    for k in ["price", "delta", "gamma", "vega"]:
        assert abs(bs[k] - mer[k]) < 1e-12, k


def test_merton_closed_form_greeks_match_finite_differences():
    """The Merton Greek formulas agree with deterministic bumps of the price formula."""
    cf, eps = digital_merton(**M), 1e-4
    up = digital_merton(**{**M, "S0": M["S0"] + eps})["price"]
    dn = digital_merton(**{**M, "S0": M["S0"] - eps})["price"]
    assert abs((up - dn) / (2 * eps) - cf["delta"]) < 1e-7
    assert abs((up - 2 * cf["price"] + dn) / eps**2 - cf["gamma"]) < 1e-5
    vu = digital_merton(**{**M, "sigma": M["sigma"] + eps})["price"]
    vd = digital_merton(**{**M, "sigma": M["sigma"] - eps})["price"]
    assert abs((vu - vd) / (2 * eps) - cf["vega"]) < 1e-6


def test_martingale_under_merton():
    """e^{-rT} S_T must average to S0; fails if the -lam*kappa drift term is missing."""
    mean, se = mgreeks.discounted_mean_ST(S0=100.0, r=0.03, sigma=0.2, T=1.0, **JUMPS,
                                          n_paths=2_000_000, seed=1)
    assert abs(mean - 100.0) < 4 * se


def test_cpp_matches_python_on_same_draws_merton():
    rng = np.random.default_rng(11)
    n = 50_000
    Z = rng.standard_normal(n)
    N = rng.poisson(JUMPS["lam"] * M["T"], n)
    J = N * JUMPS["muJ"] + JUMPS["delta"] * np.sqrt(N) * rng.standard_normal(n)
    res = mgreeks.greeks_digital_from_draws(**BS, Z=Z.tolist(), J=J.tolist(), **JUMPS)
    kappa = np.exp(JUMPS["muJ"] + 0.5 * JUMPS["delta"] ** 2) - 1
    WT = np.sqrt(M["T"]) * Z
    ST = M["S0"] * np.exp((M["r"] - 0.5 * M["sigma"] ** 2 - JUMPS["lam"] * kappa) * M["T"]
                          + M["sigma"] * WT + J)
    py_delta = np.mean(np.exp(-M["r"] * M["T"]) * (ST > M["K"]) * WT / (M["S0"] * M["sigma"] * M["T"]))
    assert abs(res["delta_malliavin"][0] - py_delta) < 1e-12


def test_malliavin_greeks_correct_under_merton():
    """Same weights as Black-Scholes, applied to Merton paths, hit the Merton closed form."""
    cf = digital_merton(**M)
    res = mgreeks.greeks_digital(**BS, n_paths=1_000_000, seed=2024, **JUMPS)
    for greek in ["delta", "gamma", "vega"]:
        est, se, _ = res[f"{greek}_malliavin"]
        assert abs(est - cf[greek]) < 4 * se, (greek, est, cf[greek], se)
    est, se, _ = res["price"]
    assert abs(est - cf["price"]) < 4 * se
