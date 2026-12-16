// greeks.hpp - bump (finite-difference) and Malliavin estimators for the
// price, Delta, Gamma and Vega of a digital call, under Black-Scholes or Merton.
//
// KEY POINT (Day 3): the Malliavin weights only use the Brownian motion W_T.
// The jumps are independent of W_T, so the SAME weights work under Merton.
#pragma once
#include <cmath>
#include <random>
#include <vector>
#include "models.hpp"

namespace mg {

// Running mean / variance accumulator
struct Stat {
    double sum = 0.0, sumsq = 0.0;
    long n = 0;
    void add(double x) { sum += x; sumsq += x * x; ++n; }
    double mean() const { return sum / n; }
    double var() const { double m = mean(); return (sumsq - n * m * m) / (n - 1); }
    double stderr_() const { return std::sqrt(var() / n); }
};

struct GreeksResult {
    Stat price;
    Stat delta_bump, gamma_bump, vega_bump;
    Stat delta_mall, gamma_mall, vega_mall;
};

// Process ONE path, given W_T and the total log-jump J.
// Bumps use common random numbers: the same (W_T, J) for every bumped price.
inline void add_path(const ModelParams& p, double WT, double J, double h_s, double h_v,
                     GreeksResult& out, Payoff kind = Payoff::Digital) {
    const double disc = std::exp(-p.r * p.T);
    const double s = p.sigma, T = p.T, S0 = p.S0;
    const double lk = p.lam * p.kappa();

    // Base path
    const double f0 = payoff(kind, terminal_price(S0, s, p, lk, WT, J), p.K);
    out.price.add(disc * f0);

    // ---- Bump estimators ----
    const double f_up = payoff(kind, terminal_price(S0 + h_s, s, p, lk, WT, J), p.K);
    const double f_dn = payoff(kind, terminal_price(S0 - h_s, s, p, lk, WT, J), p.K);
    out.delta_bump.add(disc * (f_up - f_dn) / (2.0 * h_s));
    out.gamma_bump.add(disc * (f_up - 2.0 * f0 + f_dn) / (h_s * h_s));

    const double f_vup = payoff(kind, terminal_price(S0, s + h_v, p, lk, WT, J), p.K);
    const double f_vdn = payoff(kind, terminal_price(S0, s - h_v, p, lk, WT, J), p.K);
    out.vega_bump.add(disc * (f_vup - f_vdn) / (2.0 * h_v));

    // ---- Malliavin weights (identical for Black-Scholes and Merton) ----
    const double pi_delta = WT / (S0 * s * T);
    const double pi_vega = WT * WT / (s * T) - WT - 1.0 / s;
    const double pi_gamma = pi_vega / (S0 * S0 * s * T);
    out.delta_mall.add(disc * f0 * pi_delta);
    out.gamma_mall.add(disc * f0 * pi_gamma);
    out.vega_mall.add(disc * f0 * pi_vega);
}

// Version 1: the engine draws its own random numbers.
inline GreeksResult greeks_digital(const ModelParams& p, long n_paths, unsigned long long seed,
                                   double h_s, double h_v, Payoff kind = Payoff::Digital) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::poisson_distribution<int> pois(p.lam * p.T > 0 ? p.lam * p.T : 1.0);
    const double sqrtT = std::sqrt(p.T);
    GreeksResult out;
    for (long i = 0; i < n_paths; ++i) {
        const double WT = sqrtT * N01(rng);
        const double J = draw_jump_sum(p, rng, pois, N01);
        add_path(p, WT, J, h_s, h_v, out, kind);
    }
    return out;
}

// Version 2: the caller passes standard normals Z (W_T = sqrt(T) Z) and the
// jump sums J. Used to check C++ against Python on identical draws.
inline GreeksResult greeks_digital_from_draws(const ModelParams& p, const std::vector<double>& Z,
                                              const std::vector<double>& J, double h_s, double h_v) {
    const double sqrtT = std::sqrt(p.T);
    GreeksResult out;
    for (size_t i = 0; i < Z.size(); ++i) add_path(p, sqrtT * Z[i], J.empty() ? 0.0 : J[i], h_s, h_v, out);
    return out;
}

// Martingale check: average of e^{-rT} S_T should equal S0.
inline Stat discounted_mean_ST(const ModelParams& p, long n_paths, unsigned long long seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::poisson_distribution<int> pois(p.lam * p.T > 0 ? p.lam * p.T : 1.0);
    const double sqrtT = std::sqrt(p.T), disc = std::exp(-p.r * p.T);
    const double lk = p.lam * p.kappa();
    Stat st;
    for (long i = 0; i < n_paths; ++i) {
        const double WT = sqrtT * N01(rng);
        const double J = draw_jump_sum(p, rng, pois, N01);
        st.add(disc * terminal_price(p.S0, p.sigma, p, lk, WT, J));
    }
    return st;
}

}  // namespace mg
