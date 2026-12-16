"""Day 6 - calibrate the Merton model to S&P 500 (SPX) options.

Usage (from the project folder):
    python calibrate_spx.py                 # download today's SPX chain from Yahoo (needs internet + yfinance)
    python calibrate_spx.py --csv data/spx_chain_YYYY-MM-DD.csv   # reuse a saved snapshot
    python calibrate_spx.py --synthetic     # parameter-recovery test on fake data (no internet)

Steps
  1. Get spot, 3-month T-bill rate, and option quotes for ~30, ~60, ~90 day expiries.
  2. Clean quotes: out-of-the-money only, bid > 0, tight spreads, open interest > 0,
     strikes between 80% and 115% of spot. Use mid prices.
  3. Implied dividend yield per expiry from put-call parity near the money.
  4. Market implied vols from mid prices.
  5. Fit (sigma, lam, muJ, delta) by vega-weighted least squares (= errors in vol points).
  6. Plot market vs Merton vs flat Black-Scholes smiles; save parameters.
  7. Use the fitted model to compute the digital's Greeks with the C++ engine.
"""
import argparse, json, os, sys, datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
from merton_calibration import (bs_call, bs_put, implied_vol, merton_call, model_prices,
                                calibrate, PARAM_NAMES)

np.seterr(divide="ignore", invalid="ignore")
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

TARGET_DAYS = [30, 60, 90, 180]


# ------------------------------------------------------------------ data sources
def download_yahoo():
    import yfinance as yf
    spx = yf.Ticker("^SPX")
    S0 = float(spx.history(period="5d")["Close"].iloc[-1])
    irx = float(yf.Ticker("^IRX").history(period="5d")["Close"].iloc[-1])  # 13-week T-bill, %
    r = np.log(1 + irx / 100)                                              # continuous rate
    today = dt.date.today()
    expiries = [dt.date.fromisoformat(e) for e in spx.options]
    chosen = []
    for d in TARGET_DAYS:
        e = min(expiries, key=lambda x: abs((x - today).days - d))
        if e not in chosen:
            chosen.append(e)
    rows = []
    for e in chosen:
        ch = spx.option_chain(e.isoformat())
        for df, is_call in [(ch.calls, True), (ch.puts, False)]:
            for _, o in df.iterrows():
                rows.append(dict(expiry=e.isoformat(), T=((e - today).days) / 365.0,
                                 K=o["strike"], is_call=is_call, bid=o["bid"], ask=o["ask"],
                                 oi=o.get("openInterest", 0) or 0))
    chain = pd.DataFrame(rows)
    chain["S0"], chain["r"], chain["date"] = S0, r, today.isoformat()
    path = f"data/spx_chain_{today.isoformat()}.csv"
    chain.to_csv(path, index=False)
    print(f"Saved raw snapshot: {path}")
    return chain


def synthetic_chain(seed=1):
    """Prices from KNOWN Merton parameters + noise: can the calibration recover them?"""
    rng = np.random.default_rng(seed)
    S0, r, q = 6000.0, 0.04, 0.013
    true = dict(sigma=0.12, lam=0.8, muJ=-0.12, delta=0.10)
    rows = []
    for d in TARGET_DAYS:
        T = d / 365
        for K in np.arange(0.80, 1.151, 0.025) * S0:
            c = float(merton_call(S0, K, T, r, true["sigma"], true["lam"], true["muJ"], true["delta"], q))
            iv = implied_vol(c, S0, K, T, r, q, True) + rng.normal(0, 0.002)  # +/-0.2 vol pt noise
            for is_call in (True, False):  # same vol for the call and the put (parity holds)
                noisy = bs_call(S0, K, T, r, iv, q) if is_call else bs_put(S0, K, T, r, iv, q)
                rows.append(dict(expiry=f"{d}d", T=T, K=K, is_call=is_call, bid=noisy * 0.995,
                                 ask=noisy * 1.005, oi=100, S0=S0, r=r, date="synthetic"))
    return pd.DataFrame(rows), true


# ------------------------------------------------------------------ cleaning
def implied_q(chain_T, S0, r, T):
    """Dividend yield from put-call parity at the 3 strikes closest to spot:
    C - P = S0 e^{-qT} - K e^{-rT}  =>  q = -ln((C - P + K e^{-rT}) / S0) / T."""
    c = chain_T[chain_T.is_call].set_index("K")["mid"]
    p = chain_T[~chain_T.is_call].set_index("K")["mid"]
    common = sorted(set(c.index) & set(p.index), key=lambda k: abs(k - S0))[:3]
    if not common:
        return 0.013
    qs = [-np.log((c[k] - p[k] + k * np.exp(-r * T)) / S0) / T for k in common]
    return float(np.median(qs))


def clean(chain):
    chain = chain.copy()
    chain["mid"] = 0.5 * (chain["bid"] + chain["ask"])
    S0, r = chain["S0"].iloc[0], chain["r"].iloc[0]
    chain = chain[(chain.bid > 0) & (chain.ask > chain.bid)]
    q_by_T = {T: implied_q(g, S0, r, T) for T, g in chain.groupby("T")}
    chain["q"] = chain["T"].map(q_by_T)
    otm = (chain.is_call & (chain.K >= S0)) | (~chain.is_call & (chain.K < S0))
    spread_ok = (chain.ask - chain.bid) / chain.mid < 0.25
    band = (chain.K / S0 >= 0.80) & (chain.K / S0 <= 1.15)
    chain = chain[otm & spread_ok & band & (chain.oi > 0)].copy()
    chain["iv"] = [implied_vol(m, S0, k, T, r, q, c) for m, k, T, q, c in
                   zip(chain.mid, chain.K, chain["T"], chain.q, chain.is_call)]
    chain = chain.dropna(subset=["iv"])
    chain = chain[(chain.iv > 0.03) & (chain.iv < 1.5)]
    return chain.reset_index(drop=True), S0, r, q_by_T


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    true = None
    if args.synthetic:
        raw, true = synthetic_chain()
    elif args.csv:
        raw = pd.read_csv(args.csv)
    else:
        raw = download_yahoo()

    data, S0, r, q_by_T = clean(raw)
    print(f"Spot {S0:.2f}, rate {r:.4f}, {len(data)} options after cleaning")
    for T, q in q_by_T.items():
        print(f"   T = {T*365:.0f} days: implied dividend yield {q:.4f}, "
              f"{(data['T'] == T).sum()} quotes")

    quotes = {k: data[k].to_numpy() for k in ["K", "T", "q", "is_call", "iv"]}
    quotes["price"] = data["mid"].to_numpy()
    params, rmse, fit = calibrate(quotes, S0, r)

    print("\nCalibrated Merton parameters")
    for k in PARAM_NAMES:
        line = f"   {k:<6} = {params[k]: .4f}"
        if true:
            line += f"   (true {true[k]: .4f})"
        print(line)
    print(f"   Fit error: {rmse:.2f} vol points (RMSE)")

    # Black-Scholes benchmark: one flat volatility per expiry, its error in vol points
    bs_err = np.sqrt(np.mean([(g.iv - g.iv.mean()).pow(2).mean() for _, g in data.groupby("T")])) * 100
    print(f"   Flat Black-Scholes vol per expiry: {bs_err:.2f} vol points (RMSE)")

    # model implied vols for the plot
    mp = model_prices(np.array([params[k] for k in PARAM_NAMES]), quotes, S0, r)
    data["model_iv"] = [implied_vol(p, S0, k, T, r, q, c) for p, k, T, q, c in
                        zip(mp, data.K, data["T"], data.q, data.is_call)]

    Ts = sorted(data["T"].unique())
    fig, axes = plt.subplots(1, len(Ts), figsize=(5 * len(Ts), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, T in zip(axes, Ts):
        g = data[data["T"] == T].sort_values("K")
        ax.plot(g.K / S0, g.iv * 100, "o", ms=4, label="Market")
        ax.plot(g.K / S0, g.model_iv * 100, "-", lw=2, label="Merton fit")
        ax.axhline(g.iv.mean() * 100, color="grey", ls="--", lw=1, label="Flat Black-Scholes")
        ax.set_title(f"{T*365:.0f} days")
        ax.set_xlabel("Strike / spot")
    axes[0].set_ylabel("Implied volatility (%)")
    axes[0].legend()
    label = "synthetic data" if args.synthetic else f"SPX {raw['date'].iloc[0]}"
    fig.suptitle(f"Merton calibration ({label}): {rmse:.2f} vol pts RMSE")
    fig.tight_layout()
    tag = "synthetic" if args.synthetic else "spx"
    fig.savefig(f"figures/e6_calibration_{tag}.png", dpi=150)
    print(f"\nSaved figures/e6_calibration_{tag}.png")

    out = dict(source=label, spot=S0, rate=r, n_options=len(data), rmse_vol_pts=rmse,
               flat_bs_rmse_vol_pts=bs_err, params=params, true_params=true)
    with open(f"results/calibration_{tag}.json", "w") as f:
        json.dump(out, f, indent=2)

    # Use the fitted model: Greeks of a 3-month at-the-money digital (C++ engine)
    try:
        import mgreeks
        from closed_form import digital_merton
        T = 0.25
        P = dict(S0=100.0, K=100.0, r=r, sigma=params["sigma"], T=T)
        J = dict(lam=params["lam"], muJ=params["muJ"], delta=params["delta"])
        res = mgreeks.greeks_digital(**P, n_paths=1_000_000, seed=1, **J)
        cf = digital_merton(**P, **J)
        print("\n3-month ATM digital under the calibrated Merton model (S0 rescaled to 100)")
        print(f"   {'':6}{'closed form':>13}{'Malliavin':>12}{'bump h=0.1':>12}")
        for g in ["delta", "gamma"]:
            print(f"   {g:<6}{cf[g]:>13.5f}{res[g+'_malliavin'][0]:>12.5f}{res[g+'_bump'][0]:>12.5f}")
    except ImportError:
        print("\n(Build the C++ module to also compute digital Greeks: python setup.py build_ext --inplace)")


if __name__ == "__main__":
    main()
