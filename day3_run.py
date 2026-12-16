"""Day 3 - Merton jump-diffusion: do the Malliavin weights still work?

Build first:   python setup.py build_ext --inplace
Then:          python day3_run.py
"""
import sys, os, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
import mgreeks
from closed_form import digital_bs, digital_merton

BS = dict(S0=100.0, K=100.0, r=0.03, sigma=0.20, T=1.0)
JUMPS = dict(lam=1.0, muJ=-0.10, delta=0.15)
N = 1_000_000

# 1. Martingale check
mean, se = mgreeks.discounted_mean_ST(**{k: BS[k] for k in ["S0", "r", "sigma", "T"]}, **JUMPS,
                                      n_paths=N, seed=7)
print("1. MARTINGALE CHECK  (mean of e^{-rT} S_T should be 100)")
print(f"   {mean:.3f}  +/- {1.96*se:.3f}\n")

# 2. Closed forms: how much do jumps change the digital?
bs, mer = digital_bs(**BS), digital_merton(**BS, **JUMPS)
print("2. CLOSED FORMS: Black-Scholes vs Merton")
print(f"   {'':8}{'BS':>11}{'Merton':>11}")
for k in ["price", "delta", "gamma", "vega"]:
    print(f"   {k:<8}{bs[k]:>11.5f}{mer[k]:>11.5f}")
print(f"   (Merton series used {mer['n_terms']} terms)\n")

# 3. Monte Carlo under Merton: bump vs Malliavin
t0 = time.perf_counter()
res = mgreeks.greeks_digital(**BS, n_paths=N, seed=42, h_spot=0.1, h_vol=0.01, **JUMPS)
secs = time.perf_counter() - t0
print(f"3. MERTON MONTE CARLO, {N:,} paths ({secs:.2f} s)")
print(f"   {'Greek':<7}{'true':>11}{'bump':>11}{'Malliavin':>11}{'var ratio':>11}{'Mall. error / se':>18}")
for g in ["delta", "gamma", "vega"]:
    b_est, _, b_var = res[f"{g}_bump"]
    m_est, m_se, m_var = res[f"{g}_malliavin"]
    print(f"   {g:<7}{mer[g]:>11.5f}{b_est:>11.5f}{m_est:>11.5f}{b_var/m_var:>10.0f}x"
          f"{(m_est-mer[g])/m_se:>+18.2f}")
p_est, p_se, _ = res["price"]
print(f"   price  true {mer['price']:.5f}   MC {p_est:.5f} (+/- {1.96*p_se:.5f})")
