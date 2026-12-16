"""Day 4 - the experiments for the report.

  E1  Variance per path: bump vs Malliavin, Delta/Gamma/Vega, BS and Merton
  E2  Error (RMSE) vs number of paths, digital Delta under Merton
  E3  Bump size h: bias vs noise, 1-year and 1-month digitals under Merton
  E4  Smooth call vs digital: when does Malliavin actually help?
  E5  Timing: C++ engine vs vectorised NumPy

Build first:   python setup.py build_ext --inplace
Then:          python day4_experiments.py      (about 1-2 minutes)
Outputs:       figures/*.png and results/day4_results.md
"""
import sys, os, time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
import mgreeks
from closed_form import digital_merton

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

BS = dict(S0=100.0, K=100.0, r=0.03, sigma=0.20, T=1.0)
JUMPS = dict(lam=1.0, muJ=-0.10, delta=0.15)
NO_JUMPS = dict(lam=0.0, muJ=0.0, delta=0.0)
lines = ["# Day 4 results\n"]


def log(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- E1
log("## E1. Variance per path: bump (h_spot = 0.1, h_vol = 0.01) vs Malliavin, 1,000,000 paths\n")
log("| Model | Greek | Bump var/path | Malliavin var/path | Ratio |")
log("|---|---|---|---|---|")
e1 = {}
for model, jp in [("Black-Scholes", NO_JUMPS), ("Merton", JUMPS)]:
    res = mgreeks.greeks_digital(**BS, n_paths=1_000_000, seed=1, **jp)
    for g in ["delta", "gamma", "vega"]:
        vb, vm = res[f"{g}_bump"][2], res[f"{g}_malliavin"][2]
        e1[(model, g)] = vb / vm
        log(f"| {model} | {g} | {vb:.3g} | {vm:.3g} | {vb/vm:,.0f}x |")

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(3)
for i, model in enumerate(["Black-Scholes", "Merton"]):
    vals = [e1[(model, g)] for g in ["delta", "gamma", "vega"]]
    bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=model)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,.0f}x", ha="center", fontsize=8)
ax.set_yscale("log")
ax.axhline(1, color="grey", lw=0.8, ls="--")
ax.set_xticks(x, ["Delta", "Gamma", "Vega"])
ax.set_ylabel("Bump variance / Malliavin variance (log scale)")
ax.set_title("Digital call: how much noise Malliavin removes")
ax.legend()
fig.tight_layout()
fig.savefig("figures/e1_variance_ratio.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- E2
log("\n## E2. RMSE of digital Delta vs number of paths (Merton, 100 runs per point, bump h = 0.1)\n")
true = digital_merton(**BS, **JUMPS)["delta"]
Ns = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
runs = 100
rmse_b, rmse_m = [], []
for N in Ns:
    eb, em = [], []
    for k in range(runs):
        res = mgreeks.greeks_digital(**BS, n_paths=N, seed=10_000 + k, h_spot=0.1, **JUMPS)
        eb.append(res["delta_bump"][0])
        em.append(res["delta_malliavin"][0])
    rmse_b.append(np.sqrt(np.mean((np.array(eb) - true) ** 2)))
    rmse_m.append(np.sqrt(np.mean((np.array(em) - true) ** 2)))
log("| Paths | RMSE bump | RMSE Malliavin | Relative error Malliavin |")
log("|---|---|---|---|")
for N, b, m in zip(Ns, rmse_b, rmse_m):
    log(f"| {N:,} | {b:.2e} | {m:.2e} | {m/true:.2%} |")
# paths needed for 1% relative error, from the fitted 1/sqrt(N) rate
cb = np.mean(np.array(rmse_b) * np.sqrt(Ns))
cm = np.mean(np.array(rmse_m) * np.sqrt(Ns))
need_b, need_m = (cb / (0.01 * true)) ** 2, (cm / (0.01 * true)) ** 2
log(f"\nPaths needed for 1% error: bump ~{need_b:,.0f}, Malliavin ~{need_m:,.0f} "
    f"({need_b/need_m:.0f}x fewer)")

fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(Ns, rmse_b, "o-", label="Bump (h = 0.1)")
ax.loglog(Ns, rmse_m, "s-", label="Malliavin")
ax.loglog(Ns, cm / np.sqrt(Ns), "k:", lw=0.8, label=r"slope $-1/2$")
ax.axhline(0.01 * true, color="crimson", ls="--", lw=0.8, label="1% of true Delta")
ax.set_xlabel("Number of paths")
ax.set_ylabel("RMSE of Delta")
ax.set_title("Digital Delta under Merton: error vs paths")
ax.legend()
fig.tight_layout()
fig.savefig("figures/e2_rmse_vs_paths.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- E3
log("\n## E3. Bump size h: bias and noise (Merton digital Delta, 100,000 paths x 60 runs)\n")
hs = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 5.0]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for ax, T in zip(axes, [1.0, 1 / 12]):
    P = {**BS, "T": T}
    tr = digital_merton(**P, **JUMPS)["delta"]
    bias, std, rmse = [], [], []
    mall = []
    for h in hs:
        est = []
        for k in range(60):
            res = mgreeks.greeks_digital(**P, n_paths=100_000, seed=500 + k, h_spot=h, **JUMPS)
            est.append(res["delta_bump"][0])
            if h == hs[0]:
                mall.append(res["delta_malliavin"][0])
        est = np.array(est)
        bias.append(abs(est.mean() - tr))
        std.append(est.std(ddof=1))
        rmse.append(np.sqrt(np.mean((est - tr) ** 2)))
    m_rmse = np.sqrt(np.mean((np.array(mall) - tr) ** 2))
    label = "1 year" if T == 1.0 else "1 month"
    log(f"### Maturity {label} (true Delta = {tr:.5f})\n")
    log("| h | abs bias | std | RMSE |")
    log("|---|---|---|---|")
    for h, b, s, r in zip(hs, bias, std, rmse):
        log(f"| {h} | {b:.2e} | {s:.2e} | {r:.2e} |")
    best = int(np.argmin(rmse))
    log(f"\nBest bump h = {hs[best]} with RMSE {rmse[best]:.2e}; Malliavin RMSE {m_rmse:.2e} "
        f"({rmse[best]/m_rmse:.1f}x lower than the best bump)\n")
    ax.loglog(hs, std, "o-", label="Bump: noise (std)")
    ax.loglog(hs, np.maximum(bias, 1e-12), "^-", label="Bump: |bias|")
    ax.loglog(hs, rmse, "k.-", lw=1.5, label="Bump: total error (RMSE)")
    ax.axhline(m_rmse, color="crimson", ls="--", label="Malliavin RMSE (no h needed)")
    ax.set_xlabel("Bump size h")
    ax.set_title(f"Maturity {label}")
    ax.set_ylabel("Error in Delta")
    ax.legend(fontsize=8)
fig.suptitle("Small h = noise, large h = bias; Malliavin needs no h")
fig.tight_layout()
fig.savefig("figures/e3_bump_size.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- E4
log("\n## E4. Smooth call vs digital (Merton, 1,000,000 paths, bump h = 0.1)\n")
log("| Payoff | Greek | Bump var/path | Malliavin var/path | Ratio |")
log("|---|---|---|---|---|")
for name, code in [("Digital", 0), ("Call", 1)]:
    res = mgreeks.greeks_digital(**BS, n_paths=1_000_000, seed=3, payoff=code, **JUMPS)
    for g in ["delta", "gamma"]:
        vb, vm = res[f"{g}_bump"][2], res[f"{g}_malliavin"][2]
        log(f"| {name} | {g} | {vb:.3g} | {vm:.3g} | {vb/vm:,.2f}x |")
log("\nRatio < 1 means the bump is BETTER than Malliavin for that payoff.")

# ---------------------------------------------------------------- E5
log("\n## E5. Timing, Merton, 1,000,000 paths\n")
N = 1_000_000
t0 = time.perf_counter()
mgreeks.greeks_digital(**BS, n_paths=N, seed=5, **JUMPS)
t_cpp = time.perf_counter() - t0
t0 = time.perf_counter()
rng = np.random.default_rng(5)
WT = np.sqrt(BS["T"]) * rng.standard_normal(N)
n = rng.poisson(JUMPS["lam"] * BS["T"], N)
J = n * JUMPS["muJ"] + JUMPS["delta"] * np.sqrt(n) * rng.standard_normal(N)
kap = np.exp(JUMPS["muJ"] + 0.5 * JUMPS["delta"] ** 2) - 1
ST = BS["S0"] * np.exp((BS["r"] - 0.5 * BS["sigma"] ** 2 - JUMPS["lam"] * kap) * BS["T"]
                       + BS["sigma"] * WT + J)
_ = np.mean((ST > BS["K"]) * WT)
t_np = time.perf_counter() - t0
log(f"C++ (price + 6 Greek estimators, 5 terminal prices per path, 1 thread): {t_cpp:.2f} s")
log(f"NumPy (price + Malliavin Delta only): {t_np:.2f} s")
log("Honest reading: for this simple terminal payoff, vectorised NumPy is as fast. "
    "C++ pays off for path-dependent payoffs and when multithreaded.")

with open("results/day4_results.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved figures/ and results/day4_results.md")
