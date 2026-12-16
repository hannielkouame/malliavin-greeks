"""Day 6 checks: Merton European prices and the calibration.

Run from the project folder:   python -m pytest tests -q
"""
import sys, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "python"))
import mgreeks
from merton_calibration import bs_call, merton_call, merton_put, implied_vol, bs_put


def test_merton_call_with_no_jumps_is_black_scholes():
    K = np.array([80.0, 100.0, 120.0])
    assert np.allclose(merton_call(100, K, 1, 0.03, 0.2, 0.0, -0.1, 0.15), bs_call(100, K, 1, 0.03, 0.2))


def test_merton_call_matches_cpp_monte_carlo():
    for K in [80.0, 100.0, 120.0]:
        cf = float(merton_call(100, K, 1, 0.03, 0.2, 1.0, -0.1, 0.15))
        res = mgreeks.greeks_digital(S0=100, K=K, r=0.03, sigma=0.2, T=1, n_paths=1_000_000,
                                     seed=9, payoff=1, lam=1.0, muJ=-0.1, delta=0.15)
        est, se, _ = res["price"]
        assert abs(est - cf) < 4 * se


def test_put_call_parity():
    K, T, r, q = np.array([90.0, 110.0]), 0.5, 0.03, 0.01
    c = merton_call(100, K, T, r, 0.2, 1.0, -0.1, 0.15, q)
    p = merton_put(100, K, T, r, 0.2, 1.0, -0.1, 0.15, q)
    assert np.allclose(c - p, 100 * np.exp(-q * T) - K * np.exp(-r * T))


def test_implied_vol_roundtrip():
    for K, is_call in [(90.0, False), (100.0, True), (115.0, True)]:
        price = bs_call(100, K, 0.25, 0.03, 0.23, 0.01) if is_call else bs_put(100, K, 0.25, 0.03, 0.23, 0.01)
        assert abs(implied_vol(price, 100, K, 0.25, 0.03, 0.01, is_call) - 0.23) < 1e-8


def test_calibration_recovers_known_parameters():
    import calibrate_spx as c
    from merton_calibration import calibrate
    raw, true = c.synthetic_chain(seed=1)
    data, S0, r, _ = c.clean(raw)
    quotes = {k: data[k].to_numpy() for k in ["K", "T", "q", "is_call", "iv"]}
    quotes["price"] = data["mid"].to_numpy()
    params, rmse, _ = calibrate(quotes, S0, r)
    assert rmse < 0.5                      # noise is 0.2 vol points
    assert abs(params["sigma"] - true["sigma"]) < 0.01
    assert abs(params["lam"] - true["lam"]) < 0.2
    assert abs(params["muJ"] - true["muJ"]) < 0.03
