// bindings.cpp - exposes the C++ engine to Python as the module `mgreeks`.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "greeks.hpp"

namespace py = pybind11;
using namespace mg;

// Convert the C++ result into a Python dict: {name: (estimate, std_error, var_per_path)}
static py::dict to_dict(const GreeksResult& g) {
    auto row = [](const Stat& s) { return py::make_tuple(s.mean(), s.stderr_(), s.var()); };
    py::dict d;
    d["price"] = row(g.price);
    d["delta_bump"] = row(g.delta_bump);
    d["gamma_bump"] = row(g.gamma_bump);
    d["vega_bump"] = row(g.vega_bump);
    d["delta_malliavin"] = row(g.delta_mall);
    d["gamma_malliavin"] = row(g.gamma_mall);
    d["vega_malliavin"] = row(g.vega_mall);
    return d;
}

PYBIND11_MODULE(mgreeks, m) {
    m.doc() = "Malliavin vs bump Greeks for a digital call (Black-Scholes and Merton)";

    // lam = 0 (default) gives Black-Scholes, so Day 2 calls still work unchanged.
    m.def("greeks_digital",
          [](double S0, double K, double r, double sigma, double T, long n_paths,
             unsigned long long seed, double h_spot, double h_vol, double lam, double muJ,
             double delta, int payoff) {
              ModelParams p{S0, K, r, sigma, T, lam, muJ, delta};
              return to_dict(greeks_digital(p, n_paths, seed, h_spot, h_vol,
                                            static_cast<Payoff>(payoff)));
          },
          py::arg("S0"), py::arg("K"), py::arg("r"), py::arg("sigma"), py::arg("T"),
          py::arg("n_paths"), py::arg("seed") = 42, py::arg("h_spot") = 0.1,
          py::arg("h_vol") = 0.01, py::arg("lam") = 0.0, py::arg("muJ") = 0.0,
          py::arg("delta") = 0.0, py::arg("payoff") = 0,
          "Monte Carlo Greeks. payoff=0 digital call, payoff=1 European call. "
          "lam=0 is Black-Scholes, lam>0 is Merton.");

    m.def("greeks_digital_from_draws",
          [](double S0, double K, double r, double sigma, double T, const std::vector<double>& Z,
             const std::vector<double>& J, double h_spot, double h_vol, double lam, double muJ,
             double delta) {
              ModelParams p{S0, K, r, sigma, T, lam, muJ, delta};
              return to_dict(greeks_digital_from_draws(p, Z, J, h_spot, h_vol));
          },
          py::arg("S0"), py::arg("K"), py::arg("r"), py::arg("sigma"), py::arg("T"), py::arg("Z"),
          py::arg("J") = std::vector<double>{}, py::arg("h_spot") = 0.1, py::arg("h_vol") = 0.01,
          py::arg("lam") = 0.0, py::arg("muJ") = 0.0, py::arg("delta") = 0.0,
          "Same estimators, using normals Z and jump sums J given by Python.");

    m.def("discounted_mean_ST",
          [](double S0, double r, double sigma, double T, double lam, double muJ, double delta,
             long n_paths, unsigned long long seed) {
              ModelParams p{S0, 0.0, r, sigma, T, lam, muJ, delta};
              Stat s = discounted_mean_ST(p, n_paths, seed);
              return py::make_tuple(s.mean(), s.stderr_());
          },
          py::arg("S0"), py::arg("r"), py::arg("sigma"), py::arg("T"), py::arg("lam"),
          py::arg("muJ"), py::arg("delta"), py::arg("n_paths"), py::arg("seed") = 42,
          "Martingale check: mean of e^{-rT} S_T (should equal S0).");
}
