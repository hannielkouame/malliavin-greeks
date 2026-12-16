// models.hpp - path simulation for the Malliavin Greeks project
//   Day 2: Black-Scholes terminal price
//   Day 3: Merton jump-diffusion (Black-Scholes is the special case lambda = 0)
#pragma once
#include <cmath>
#include <random>

namespace mg {

// Merton jump-diffusion parameters. Setting lam = 0 gives Black-Scholes.
struct ModelParams {
    double S0;          // spot
    double K;           // strike
    double r;           // risk-free rate (continuous)
    double sigma;       // diffusion volatility
    double T;           // maturity in years
    double lam = 0.0;   // jump intensity (expected jumps per year)
    double muJ = 0.0;   // mean of each log-jump
    double delta = 0.0; // std dev of each log-jump

    // kappa = E[e^Y] - 1, the average percentage jump.
    double kappa() const { return std::exp(muJ + 0.5 * delta * delta) - 1.0; }
};

// Terminal price given the Brownian motion W_T and the total log-jump J:
//   S_T = S0 * exp((r - sigma^2/2 - lam*kappa) T + sigma W_T + J)
// The -lam*kappa term keeps e^{-rT} S_T a martingale (fair price under Q).
// lam_kappa = lam * kappa is passed in so exp() for kappa is not recomputed on every path.
inline double terminal_price(double S0, double sigma, const ModelParams& p, double lam_kappa,
                             double WT, double J) {
    const double drift = (p.r - 0.5 * sigma * sigma - lam_kappa) * p.T;
    return S0 * std::exp(drift + sigma * WT + J);
}

// Total log-jump over [0, T]: draw N ~ Poisson(lam T), then the sum of N
// independent N(muJ, delta^2) jumps, which is N(N muJ, N delta^2).
inline double draw_jump_sum(const ModelParams& p, std::mt19937_64& rng,
                            std::poisson_distribution<int>& pois,
                            std::normal_distribution<double>& N01) {
    if (p.lam <= 0.0) return 0.0;
    const int n = pois(rng);
    if (n == 0) return 0.0;
    return n * p.muJ + p.delta * std::sqrt(static_cast<double>(n)) * N01(rng);
}

// Digital (cash-or-nothing) call: pays 1 if S_T > K.
inline double digital_payoff(double ST, double K) { return ST > K ? 1.0 : 0.0; }

// European call: pays max(S_T - K, 0). Used on Day 4 to show that for a SMOOTH
// payoff, bumping already works well and Malliavin brings little.
inline double call_payoff(double ST, double K) { return ST > K ? ST - K : 0.0; }

enum class Payoff { Digital = 0, Call = 1 };

inline double payoff(Payoff kind, double ST, double K) {
    return kind == Payoff::Digital ? digital_payoff(ST, K) : call_payoff(ST, K);
}

}  // namespace mg
