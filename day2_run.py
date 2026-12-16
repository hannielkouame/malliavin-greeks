"""Day 2 - run the C++ engine and compare bump vs Malliavin for Delta, Gamma, Vega.

Build first:   python setup.py build_ext --inplace
Then:          python day2_run.py
"""
import sys, os, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
import mgreeks
from closed_form import digital_bs

P = dict(S0=100.0, K=100.0, r=0.03, sigma=0.20, T=1.0)
N = 1_000_000

cf = digital_bs(**P)
t0 = time.perf_counter()
res = mgreeks.greeks_digital(**P, n_paths=N, seed=42, h_spot=0.1, h_vol=0.01)
secs = time.perf_counter() - t0

print(f"C++ engine: {N:,} paths in {secs:.2f} s  ->  {N/secs/1e6:.1f} million paths/s")
print("(each path computes price + 6 Greek estimators, i.e. 5 terminal prices)\n")
print(f"{'Greek':<7}{'true':>11}{'bump':>11}{'Malliavin':>11}{'var ratio':>11}")
for g in ["delta", "gamma", "vega"]:
    b_est, _, b_var = res[f"{g}_bump"]
    m_est, _, m_var = res[f"{g}_malliavin"]
    print(f"{g:<7}{cf[g]:>11.5f}{b_est:>11.5f}{m_est:>11.5f}{b_var/m_var:>10.0f}x")
p_est, p_se, _ = res["price"]
print(f"\nprice   true {cf['price']:.5f}   MC {p_est:.5f} (+/- {1.96*p_se:.5f})")

# Python speed for comparison (vectorised NumPy, Malliavin Delta only)
t0 = time.perf_counter()
rng = np.random.default_rng(42)
WT = np.sqrt(P["T"]) * rng.standard_normal(N)
ST = P["S0"] * np.exp((P["r"] - 0.5 * P["sigma"] ** 2) * P["T"] + P["sigma"] * WT)
_ = np.mean(np.exp(-P["r"] * P["T"]) * (ST > P["K"]) * WT / (P["S0"] * P["sigma"] * P["T"]))
print(f"\nNumPy, Malliavin Delta only: {N:,} paths in {time.perf_counter()-t0:.2f} s")
