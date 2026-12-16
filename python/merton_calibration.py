"""Day 6 - Merton European option prices and calibration to an option smile.

Merton (1976) call price = Poisson mixture of Black-Scholes prices:
    C = sum_n  e^{-lam' T} (lam' T)^n / n!  *  BS_call(S0, K, T, r_n, sigma_n, q)
    lam'      = lam (1 + kappa)
    sigma_n^2 = sigma^2 + n delta^2 / T
    r_n       = r - lam kappa + n ln(1 + kappa) / T
Puts come from put-call parity: P = C - S0 e^{-qT} + K e^{-rT}.

Calibration: find (sigma, lam, muJ, delta) that minimise the vega-weighted price errors
    (model price - market price) / market BS vega   ~  implied-vol error,
so every option counts in "volatility points", whatever its price level.
"""
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm, poisson


# ----------------------------------------------------------------- Black-Scholes
def bs_call(S0, K, T, r, sigma, q=0.0):
    sigma = np.maximum(sigma, 1e-12)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S0, K, T, r, sigma, q=0.0):
    return bs_call(S0, K, T, r, sigma, q) - S0 * np.exp(-q * T) + K * np.exp(-r * T)


def bs_vega(S0, K, T, r, sigma, q=0.0):
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S0 * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, S0, K, T, r, q=0.0, is_call=True):
    """Black-Scholes implied volatility by root finding. NaN if no solution."""
    f = (lambda s: bs_call(S0, K, T, r, s, q) - price) if is_call else \
        (lambda s: bs_put(S0, K, T, r, s, q) - price)
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-10)
    except ValueError:
        return np.nan


# ----------------------------------------------------------------- Merton
def merton_call(S0, K, T, r, sigma, lam, muJ, delta, q=0.0, tol=1e-12, n_max=100):
    K = np.asarray(K, dtype=float)
    kappa = np.exp(muJ + 0.5 * delta**2) - 1.0
    lam_p = lam * (1.0 + kappa)
    price = np.zeros_like(K)
    mass = 0.0
    for n in range(n_max + 1):
        pn = poisson.pmf(n, lam_p * T) if lam > 0 else (1.0 if n == 0 else 0.0)
        sig_n = np.sqrt(sigma**2 + n * delta**2 / T)
        r_n = r - lam * kappa + (n * np.log1p(kappa) / T if lam > 0 else 0.0)
        # Classic Merton formula: each term is a BS call with rate r_n and vol sigma_n
        price += pn * bs_call(S0, K, T, r_n, sig_n, q)
        mass += pn
        if 1.0 - mass < tol or lam == 0:
            break
    return price


def merton_put(S0, K, T, r, sigma, lam, muJ, delta, q=0.0):
    K = np.asarray(K, dtype=float)
    return merton_call(S0, K, T, r, sigma, lam, muJ, delta, q) - S0 * np.exp(-q * T) + K * np.exp(-r * T)


# ----------------------------------------------------------------- Calibration
PARAM_NAMES = ["sigma", "lam", "muJ", "delta"]
LOWER = np.array([0.01, 0.0, -1.0, 0.01])
UPPER = np.array([1.0, 5.0, 0.5, 1.0])


def model_prices(theta, quotes, S0, r):
    """quotes: dict of arrays K, T, q, is_call (q = dividend yield of that maturity)."""
    sigma, lam, muJ, delta = theta
    out = np.empty(len(quotes["K"]))
    for T in np.unique(quotes["T"]):
        m = quotes["T"] == T
        K = quotes["K"][m]
        q = float(quotes["q"][m][0])
        c = merton_call(S0, K, T, r, sigma, lam, muJ, delta, q)
        p = c - S0 * np.exp(-q * T) + K * np.exp(-r * T)
        out[m] = np.where(quotes["is_call"][m], c, p)
    return out


def calibrate(quotes, S0, r, starts=None, seed=0):
    """Vega-weighted least squares, several starting points; returns the best fit.
    quotes: dict of numpy arrays K, T, q, is_call, price, iv."""
    vega = bs_vega(S0, quotes["K"], quotes["T"], r, quotes["iv"], quotes["q"])
    # Floor the vega so far out-of-the-money quotes (tiny vega) cannot dominate the fit
    vega = np.maximum(vega, 0.05 * vega.max())

    def resid(theta):
        return (model_prices(theta, quotes, S0, r) - quotes["price"]) / vega

    if starts is None:
        rng = np.random.default_rng(seed)
        starts = [np.array([0.15, 0.5, -0.10, 0.10]), np.array([0.10, 1.5, -0.20, 0.15])]
        starts += [LOWER + rng.random(4) * (UPPER - LOWER) * np.array([0.5, 0.6, 1, 0.5])
                   for _ in range(4)]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, LOWER + 1e-6, UPPER - 1e-6)
        fit = least_squares(resid, x0, bounds=(LOWER, UPPER), x_scale="jac", max_nfev=400)
        if best is None or fit.cost < best.cost:
            best = fit
    # Report the error exactly in implied-vol points (invert each model price)
    mp = model_prices(best.x, quotes, S0, r)
    model_iv = np.array([implied_vol(p, S0, k, T, r, q, c) for p, k, T, q, c in
                         zip(mp, quotes["K"], quotes["T"], quotes["q"], quotes["is_call"])])
    rmse_volpts = np.sqrt(np.nanmean((model_iv - quotes["iv"]) ** 2)) * 100
    return dict(zip(PARAM_NAMES, best.x)), rmse_volpts, best
