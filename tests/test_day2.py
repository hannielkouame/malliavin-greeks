"""Day 2 checks for the C++ engine.

Run from the project folder:   python -m pytest tests -q
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import mgreeks
from closed_form import digital_bs

P = dict(S0=100.0, K=100.0, r=0.03, sigma=0.20, T=1.0)


def test_closed_form_greeks_match_finite_differences():
    """Sanity check of the closed forms themselves (deterministic bump on the formula)."""
    cf, eps = digital_bs(**P), 1e-4
    up = digital_bs(**{**P, "S0": P["S0"] + eps})["price"]
    dn = digital_bs(**{**P, "S0": P["S0"] - eps})["price"]
    assert abs((up - dn) / (2 * eps) - cf["delta"]) < 1e-7
    assert abs((up - 2 * cf["price"] + dn) / eps**2 - cf["gamma"]) < 1e-5
    vu = digital_bs(**{**P, "sigma": P["sigma"] + eps})["price"]
    vd = digital_bs(**{**P, "sigma": P["sigma"] - eps})["price"]
    assert abs((vu - vd) / (2 * eps) - cf["vega"]) < 1e-6


def test_cpp_matches_python_on_same_normals():
    """Same draws Z in Python and C++ -> identical Malliavin Delta (to machine precision)."""
    rng = np.random.default_rng(7)
    Z = rng.standard_normal(50_000)
    res = mgreeks.greeks_digital_from_draws(**P, Z=Z.tolist())
    WT = np.sqrt(P["T"]) * Z
    ST = P["S0"] * np.exp((P["r"] - 0.5 * P["sigma"] ** 2) * P["T"] + P["sigma"] * WT)
    py_delta = np.mean(np.exp(-P["r"] * P["T"]) * (ST > P["K"]) * WT / (P["S0"] * P["sigma"] * P["T"]))
    assert abs(res["delta_malliavin"][0] - py_delta) < 1e-12


def test_estimators_within_4_standard_errors_of_truth():
    """Each Malliavin estimate must sit within 4 standard errors of the closed form."""
    cf = digital_bs(**P)
    res = mgreeks.greeks_digital(**P, n_paths=1_000_000, seed=123)
    for greek in ["delta", "gamma", "vega"]:
        est, se, _ = res[f"{greek}_malliavin"]
        assert abs(est - cf[greek]) < 4 * se, (greek, est, cf[greek], se)
    est, se, _ = res["price"]
    assert abs(est - cf["price"]) < 4 * se
