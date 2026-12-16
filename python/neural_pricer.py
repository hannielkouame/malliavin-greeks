"""Day 7 - neural-network pricer for the digital call under Merton.

Idea (differential machine learning):
  * Each training point is a random set of inputs
        x = (ln(S0/K), T, sigma, lam, muJ, delta)
    labelled by a Monte Carlo PRICE and a Monte Carlo DELTA from the C++ engine.
  * The network learns price(x). Its Delta is not a separate output: it comes from
    differentiating the network with respect to ln(S0/K) (automatic differentiation).
  * "Differential" training puts BOTH errors in the loss:
        loss = MSE(price) + w * MSE(network Delta - Malliavin Delta)
    Here Malliavin matters: the bump Delta of a digital is very noisy, and the
    pathwise Delta of a digital is zero on every path, so classic differential ML
    has no usable Delta labels for digitals. Malliavin Deltas are unbiased and stable.
"""
import numpy as np
import torch
import torch.nn as nn

R = 0.03          # risk-free rate, fixed
K = 100.0         # strike, fixed; spot moves through ln(S0/K)

# Input ranges (the network is only trusted inside them)
LOW = np.array([-0.30, 0.10, 0.10, 0.0, -0.25, 0.05])
HIGH = np.array([0.30, 1.00, 0.35, 2.0, 0.05, 0.25])
NAMES = ["log_moneyness", "T", "sigma", "lam", "muJ", "delta"]


def sample_inputs(n, rng):
    return LOW + rng.random((n, 6)) * (HIGH - LOW)


def mc_labels(X, n_paths, seed=0):
    """Price and dPrice/d(log moneyness) = S0 * Delta, from the C++ engine (Malliavin Delta)."""
    import mgreeks
    price, dprice = np.empty(len(X)), np.empty(len(X))
    for i, (x, T, s, lam, mu, d) in enumerate(X):
        S0 = K * np.exp(x)
        res = mgreeks.greeks_digital(S0=S0, K=K, r=R, sigma=s, T=T, n_paths=n_paths,
                                     seed=seed + i, lam=lam, muJ=mu, delta=d)
        price[i] = res["price"][0]
        dprice[i] = S0 * res["delta_malliavin"][0]
    return price, dprice


def exact_labels(X):
    """Closed-form Merton price and S0 * Delta (for testing only)."""
    from closed_form import digital_merton
    price, dprice = np.empty(len(X)), np.empty(len(X))
    for i, (x, T, s, lam, mu, d) in enumerate(X):
        S0 = K * np.exp(x)
        cf = digital_merton(S0, K, R, s, T, lam, mu, d)
        price[i], dprice[i] = cf["price"], S0 * cf["delta"]
    return price, dprice


class PricerNet(nn.Module):
    """Small MLP. Inputs are scaled to [-1, 1]; softplus keeps the function smooth,
    which matters because we differentiate it."""

    def __init__(self, width=64, depth=3):
        super().__init__()
        layers, d_in = [], 6
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Softplus()]
            d_in = width
        layers += [nn.Linear(d_in, 1)]
        self.net = nn.Sequential(*layers)
        self.register_buffer("lo", torch.tensor(LOW, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(HIGH, dtype=torch.float32))

    def forward(self, x):
        z = 2 * (x - self.lo) / (self.hi - self.lo) - 1
        return self.net(z).squeeze(-1)

    def price_and_dprice(self, x):
        """Price and its derivative w.r.t. log moneyness (column 0) via autograd."""
        x = x.clone().requires_grad_(True)
        p = self(x)
        g = torch.autograd.grad(p.sum(), x, create_graph=self.training)[0][:, 0]
        return p, g


def train(X, price, dprice, use_delta, epochs=400, batch=256, lr=3e-3, seed=0, verbose=False):
    torch.manual_seed(seed)
    model = PricerNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt = torch.tensor(X, dtype=torch.float32)
    Pt = torch.tensor(price, dtype=torch.float32)
    Dt = torch.tensor(dprice, dtype=torch.float32)
    # scale the two losses so each counts about equally
    w = float(Pt.var() / Dt.var()) if use_delta else 0.0
    n = len(X)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if use_delta:
                p, g = model.price_and_dprice(Xt[idx])
                loss = ((p - Pt[idx]) ** 2).mean() + w * ((g - Dt[idx]) ** 2).mean()
            else:
                p = model(Xt[idx])
                loss = ((p - Pt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if verbose and ep % 100 == 0:
            print(f"      epoch {ep:4d}  loss {loss.item():.3e}")
    model.eval()
    return model


def predict(model, X):
    Xt = torch.tensor(X, dtype=torch.float32)
    p, g = model.price_and_dprice(Xt)
    return p.detach().numpy(), g.detach().numpy()
