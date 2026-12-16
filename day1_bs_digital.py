"""
Day 1 - Malliavin Greeks for Jump Models
Python prototype under Black-Scholes for a digital (cash-or-nothing) call.

Steps
  1. Closed-form price and Delta of the digital call (the "truth").
  2. Monte Carlo price, and check that it converges to the closed form.
  3. Delta three ways:
       - bump (finite differences) with common random numbers, for several h
       - Malliavin weight  pi = W_T / (S0 * sigma * T)
     and compare each with the true Delta.
  4. Repeat many independent runs to measure error (RMSE) and variance.

Run:  python day1_bs_digital.py
"""

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Parameters (same as the project doc)
# ------------------------------------------------------------------
S0, K, r, sigma, T = 100.0, 100.0, 0.03, 0.20, 1.0
SEED = 42


# ------------------------------------------------------------------
# 1. Closed form (Black-Scholes digital call paying $1 if S_T > K)
# ------------------------------------------------------------------
def d2(S0, K, r, sigma, T):
    return (np.log(S0 / K) + (r - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def digital_price_bs(S0, K, r, sigma, T):
    return np.exp(-r * T) * norm.cdf(d2(S0, K, r, sigma, T))


def digital_delta_bs(S0, K, r, sigma, T):
    return np.exp(-r * T) * norm.pdf(d2(S0, K, r, sigma, T)) / (S0 * sigma * np.sqrt(T))


# ------------------------------------------------------------------
# Simulation helpers
# ------------------------------------------------------------------
def simulate_WT(n, T, rng):
    """Brownian motion at time T: W_T ~ N(0, T)."""
    return np.sqrt(T) * rng.standard_normal(n)


def terminal_price(S0, r, sigma, T, WT):
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * WT)


def digital_payoff(ST, K):
    return (ST > K).astype(float)


# ------------------------------------------------------------------
# 2. Monte Carlo price
# ------------------------------------------------------------------
def mc_price(n, rng):
    WT = simulate_WT(n, T, rng)
    ST = terminal_price(S0, r, sigma, T, WT)
    disc_payoff = np.exp(-r * T) * digital_payoff(ST, K)
    return disc_payoff.mean(), disc_payoff.std(ddof=1) / np.sqrt(n)


# ------------------------------------------------------------------
# 3. Delta estimators. Each returns the per-path samples, so we can
#    compute both the estimate (mean) and the variance per path.
# ------------------------------------------------------------------
def delta_bump_samples(WT, h):
    """Central difference with common random numbers (same WT for up and down)."""
    S_up = terminal_price(S0 + h, r, sigma, T, WT)
    S_dn = terminal_price(S0 - h, r, sigma, T, WT)
    return np.exp(-r * T) * (digital_payoff(S_up, K) - digital_payoff(S_dn, K)) / (2 * h)


def delta_malliavin_samples(WT):
    """Malliavin / likelihood-ratio weight: pi = W_T / (S0 * sigma * T)."""
    ST = terminal_price(S0, r, sigma, T, WT)
    weight = WT / (S0 * sigma * T)
    return np.exp(-r * T) * digital_payoff(ST, K) * weight


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    true_price = digital_price_bs(S0, K, r, sigma, T)
    true_delta = digital_delta_bs(S0, K, r, sigma, T)

    print("=" * 64)
    print("1. CLOSED FORM")
    print(f"   Digital price = {true_price:.6f}")
    print(f"   Digital Delta = {true_delta:.6f}")

    print("\n2. MONTE CARLO PRICE (should converge to the closed form)")
    for n in [1_000, 10_000, 100_000, 1_000_000]:
        p, se = mc_price(n, rng)
        print(f"   N = {n:>9,}: price = {p:.6f}  (+/- {1.96*se:.6f}),  error = {p-true_price:+.6f}")

    print("\n3. DELTA, one run with N = 100,000 paths")
    n = 100_000
    WT = simulate_WT(n, T, rng)
    print(f"   {'method':<24}{'estimate':>10}{'error':>11}{'var/path':>12}")
    rows = {}
    for h in [0.01, 0.1, 1.0]:
        s = delta_bump_samples(WT, h)
        rows[f"bump h={h}"] = s
    rows["Malliavin"] = delta_malliavin_samples(WT)
    for name, s in rows.items():
        print(f"   {name:<24}{s.mean():>10.5f}{s.mean()-true_delta:>+11.5f}{s.var(ddof=1):>12.4f}")
    v_mall = rows["Malliavin"].var(ddof=1)
    for h in [0.01, 0.1, 1.0]:
        ratio = rows[f"bump h={h}"].var(ddof=1) / v_mall
        print(f"   Variance ratio bump(h={h}) / Malliavin = {ratio:,.1f}x")

    print("\n4. RMSE over 200 independent runs, N = 10,000 paths each")
    runs, n = 200, 10_000
    est = {k: [] for k in ["bump h=0.01", "bump h=0.1", "bump h=1.0", "Malliavin"]}
    for _ in range(runs):
        WT = simulate_WT(n, T, rng)
        for h in [0.01, 0.1, 1.0]:
            est[f"bump h={h}"].append(delta_bump_samples(WT, h).mean())
        est["Malliavin"].append(delta_malliavin_samples(WT).mean())
    print(f"   {'method':<16}{'mean':>10}{'bias':>11}{'std':>10}{'RMSE':>10}")
    for name, v in est.items():
        v = np.array(v)
        bias, std = v.mean() - true_delta, v.std(ddof=1)
        print(f"   {name:<16}{v.mean():>10.5f}{bias:>+11.5f}{std:>10.5f}{np.sqrt(bias**2+std**2):>10.5f}")

    # Chart: distribution of the 200 estimates per method
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(est.keys())
    ax.boxplot([est[k] for k in names], tick_labels=names, showfliers=False)
    ax.axhline(true_delta, color="crimson", linestyle="--", label=f"true Delta = {true_delta:.4f}")
    ax.set_ylabel("Delta estimate (200 runs, 10,000 paths each)")
    ax.set_title("Digital call Delta under Black-Scholes: bump vs Malliavin")
    ax.legend()
    fig.tight_layout()
    fig.savefig("day1_delta_boxplot.png", dpi=150)
    print("\nChart saved: day1_delta_boxplot.png")
