"""Closed-form price and Greeks of a digital (cash-or-nothing) call.

Black-Scholes:
    price = e^{-rT} N(d2)
    Delta = e^{-rT} phi(d2) / (S0 sigma sqrt(T))
    Gamma = -e^{-rT} phi(d2) d1 / (S0^2 sigma^2 T)
    Vega  = -e^{-rT} phi(d2) d1 / sigma

Merton (Day 3): condition on the number of jumps n ~ Poisson(lam T).
Given n, ln S_T is normal with
    m_n = ln S0 + (r - sigma^2/2 - lam kappa) T + n muJ
    v_n = sigma^2 T + n delta^2
so with d_n = (m_n - ln K) / sqrt(v_n):
    price = e^{-rT} sum_n P(n) N(d_n)
    Delta = e^{-rT} sum_n P(n) phi(d_n) / (S0 sqrt(v_n))
    Gamma = -e^{-rT} sum_n P(n) phi(d_n) (d_n + sqrt(v_n)) / (S0^2 v_n)
    Vega  = e^{-rT} sum_n P(n) phi(d_n) * dd_n/dsigma,
            dd_n/dsigma = -(sigma T / sqrt(v_n)) (1 + d_n / sqrt(v_n))
(Vega here = sensitivity to the diffusion volatility sigma, with jumps fixed.)
"""
import numpy as np
from scipy.stats import norm, poisson


def _d1_d2(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def digital_bs(S0, K, r, sigma, T):
    d1, d2 = _d1_d2(S0, K, r, sigma, T)
    disc, pdf = np.exp(-r * T), norm.pdf(d2)
    return {
        "price": disc * norm.cdf(d2),
        "delta": disc * pdf / (S0 * sigma * np.sqrt(T)),
        "gamma": -disc * pdf * d1 / (S0**2 * sigma**2 * T),
        "vega": -disc * pdf * d1 / sigma,
    }


def digital_merton(S0, K, r, sigma, T, lam, muJ, delta, tol=1e-14, n_max=200):
    """Poisson-mixture closed form. Stops when the remaining Poisson mass < tol."""
    kappa = np.exp(muJ + 0.5 * delta**2) - 1.0
    disc = np.exp(-r * T)
    out = {"price": 0.0, "delta": 0.0, "gamma": 0.0, "vega": 0.0, "n_terms": 0}
    mass = 0.0
    for n in range(n_max + 1):
        pn = poisson.pmf(n, lam * T) if lam > 0 else (1.0 if n == 0 else 0.0)
        m = np.log(S0) + (r - 0.5 * sigma**2 - lam * kappa) * T + n * muJ
        v = sigma**2 * T + n * delta**2
        sv = np.sqrt(v)
        d = (m - np.log(K)) / sv
        phi = norm.pdf(d)
        out["price"] += pn * norm.cdf(d)
        out["delta"] += pn * phi / (S0 * sv)
        out["gamma"] += -pn * phi * (d + sv) / (S0**2 * v)
        out["vega"] += pn * phi * (-(sigma * T / sv) * (1.0 + d / sv))
        mass += pn
        out["n_terms"] = n + 1
        if 1.0 - mass < tol or lam == 0:
            break
    for k in ["price", "delta", "gamma", "vega"]:
        out[k] *= disc
    return out
