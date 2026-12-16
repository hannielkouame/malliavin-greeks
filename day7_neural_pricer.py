"""Day 7 - train and validate the neural pricer.

Build the C++ module first:  python setup.py build_ext --inplace
Then:                        python day7_neural_pricer.py      (about 5-10 minutes on a laptop)

Experiments
  N1  Accuracy on 2,000 unseen test points vs the closed form (price and Delta)
  N2  Price-only vs differential (price + Malliavin Delta) training, small and large data
  N3  Where it fails: Delta error by maturity and moneyness
  N4  Speed: network vs closed form vs Monte Carlo
Outputs: figures/e7_*.png, results/day7_results.md, results/neural_pricer.pt
"""
import os, sys, time
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
from neural_pricer import (sample_inputs, mc_labels, exact_labels, train, predict, K, R)

torch.set_num_threads(max(1, os.cpu_count() or 1))
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
lines = ["# Day 7 results: neural pricer\n"]


def log(s=""):
    print(s)
    lines.append(s)


N_TRAIN, N_TEST, PATHS = 10_000, 2_000, 10_000

# ------------------------------------------------------------ data
path = "data/nn_dataset.npz"
if os.path.exists(path):
    d = np.load(path)
    Xtr, Ptr, Dtr, Xte, Pte, Dte = (d[k] for k in ["Xtr", "Ptr", "Dtr", "Xte", "Pte", "Dte"])
    print(f"Loaded {path}")
else:
    rng = np.random.default_rng(2026)
    t0 = time.perf_counter()
    Xtr = sample_inputs(N_TRAIN, rng)
    Ptr, Dtr = mc_labels(Xtr, PATHS, seed=1)
    print(f"Training labels: {N_TRAIN:,} points x {PATHS:,} paths in {time.perf_counter()-t0:.0f} s")
    Xte = sample_inputs(N_TEST, rng)
    Pte, Dte = exact_labels(Xte)
    np.savez(path, Xtr=Xtr, Ptr=Ptr, Dtr=Dtr, Xte=Xte, Pte=Pte, Dte=Dte)

# label noise, for reference: MC labels vs closed form on 200 training points
Pex, Dex = exact_labels(Xtr[:200])
log(f"Monte Carlo label noise ({PATHS:,} paths): price {np.sqrt(np.mean((Ptr[:200]-Pex)**2)):.4f}, "
    f"S0*Delta {np.sqrt(np.mean((Dtr[:200]-Dex)**2)):.4f} (RMSE)\n")


def metrics(model):
    p, g = predict(model, Xte)
    return (np.sqrt(np.mean((p - Pte) ** 2)), np.max(np.abs(p - Pte)),
            np.sqrt(np.mean((g - Dte) ** 2)), np.max(np.abs(g - Dte)), p, g)


# ------------------------------------------------------------ N2 (includes N1)
log("## N1-N2. Test accuracy vs closed form (2,000 unseen points)\n")
log("Delta is reported as S0 x Delta (sensitivity to a 100% move in log-spot).\n")
log("| Training points | Labels used | Price RMSE | Price max error | Delta RMSE | Delta max error |")
log("|---|---|---|---|---|---|")
models = {}
for n in [1_000, 10_000]:
    for use_delta in [False, True]:
        t0 = time.perf_counter()
        epochs = 400 if n == 10_000 else 1500
        m = train(Xtr[:n], Ptr[:n], Dtr[:n], use_delta, epochs=epochs, seed=0)
        rp, mp, rd, md, _, _ = metrics(m)
        label = "price + Malliavin Delta" if use_delta else "price only"
        log(f"| {n:,} | {label} | {rp:.4f} | {mp:.4f} | {rd:.4f} | {md:.4f} |")
        print(f"      (trained in {time.perf_counter()-t0:.0f} s)")
        models[(n, use_delta)] = m

best = models[(10_000, True)]
torch.save(best.state_dict(), "results/neural_pricer.pt")
rp, mp, rd, md, p_hat, g_hat = metrics(best)
log(f"\nBest model (10,000 points, differential): price within {rp*100:.2f} cents RMSE on a $1 digital, "
    f"Delta RMSE {rd:.4f}.")

# scatter: predicted vs exact
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].scatter(Pte, p_hat, s=4, alpha=0.5)
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set(xlabel="Exact price", ylabel="Network price", title=f"Price (RMSE {rp:.4f})")
lim = [Dte.min(), Dte.max()]
axes[1].scatter(Dte, g_hat, s=4, alpha=0.5, color="tab:orange")
axes[1].plot(lim, lim, "k--", lw=0.8)
axes[1].set(xlabel="Exact S0 x Delta", ylabel="Network S0 x Delta (autodiff)",
            title=f"Delta (RMSE {rd:.4f})")
fig.suptitle("Neural pricer vs closed form on 2,000 unseen inputs (Merton digital)")
fig.tight_layout()
fig.savefig("figures/e7_accuracy.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------ N3 failure regions
log("\n## N3. Where the network is least accurate (Delta RMSE by bucket)\n")
err = np.abs(g_hat - Dte)
Tb = np.digitize(Xte[:, 1], [0.25, 0.5, 0.75])
Mb = np.digitize(Xte[:, 0], [-0.15, -0.05, 0.05, 0.15])
T_lab = ["0.10-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00"]
M_lab = ["deep OTM", "OTM", "ATM", "ITM", "deep ITM"]
grid = np.full((4, 5), np.nan)
for i in range(4):
    for j in range(5):
        m = (Tb == i) & (Mb == j)
        if m.sum() > 5:
            grid[i, j] = np.sqrt(np.mean(err[m] ** 2))
worst = np.unravel_index(np.nanargmax(grid), grid.shape)
log(f"Worst bucket: maturity {T_lab[worst[0]]} years, {M_lab[worst[1]]} "
    f"(Delta RMSE {grid[worst]:.4f} vs {rd:.4f} overall).")
log("Short-dated digitals near the strike have the sharpest Delta, so they are hardest to learn.")
log("Outside the training ranges (e.g. T < 0.1 or sigma > 0.35) the network is not valid.")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
im = ax.imshow(grid, cmap="Reds", aspect="auto")
ax.set_xticks(range(5), M_lab)
ax.set_yticks(range(4), T_lab)
ax.set_xlabel("Moneyness ln(S0/K)")
ax.set_ylabel("Maturity (years)")
for i in range(4):
    for j in range(5):
        if not np.isnan(grid[i, j]):
            dark = grid[i, j] > 0.6 * np.nanmax(grid)
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else "black")
fig.colorbar(im, label="Delta RMSE")
ax.set_title("Neural pricer: where Delta errors concentrate")
fig.tight_layout()
fig.savefig("figures/e7_failure_regions.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------ N4 speed
log("\n## N4. Speed for 2,000 (price, Delta) evaluations\n")
t0 = time.perf_counter()
predict(best, Xte)
t_nn = time.perf_counter() - t0
t0 = time.perf_counter()
exact_labels(Xte[:200])
t_cf = (time.perf_counter() - t0) * 10
t0 = time.perf_counter()
mc_labels(Xte[:20], 100_000)
t_mc = (time.perf_counter() - t0) * 100
log(f"| Method | Time | vs network |")
log(f"|---|---|---|")
log(f"| Neural network (batch) | {t_nn*1000:.1f} ms | 1x |")
log(f"| Closed form (Python loop) | {t_cf*1000:.0f} ms | {t_cf/t_nn:,.0f}x slower |")
log(f"| Monte Carlo, 100,000 paths each (C++) | {t_mc:.1f} s | {t_mc/t_nn:,.0f}x slower |")
log("\nThe Merton digital has a closed form, so here the network is a proof of concept: "
    "the same method applies to products with no closed form (barriers, baskets), where "
    "Monte Carlo is the only alternative.")

with open("results/day7_results.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved figures/e7_*.png, results/day7_results.md, results/neural_pricer.pt")
