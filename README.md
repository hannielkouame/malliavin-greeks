# Malliavin Greeks for Jump Models

[![tests](https://github.com/hannielkouame/malliavin-greeks/actions/workflows/tests.yml/badge.svg)](https://github.com/hannielkouame/malliavin-greeks/actions/workflows/tests.yml)

Monte Carlo Greeks for digital options under a **Merton jump-diffusion**, comparing
finite differences ("bump") with **Malliavin integration-by-parts weights**.
C++17 engine, Python interface (pybind11), closed-form benchmarks and automated tests.

📄 **Full write-up:** [`report/validation_report.pdf`](report/validation_report.pdf)

## Key results (1,000,000 paths, Merton model)

| | Bump (h = 0.1) | Malliavin |
|---|---|---|
| Digital Delta: variance per path | 83× higher | — |
| Digital Gamma | wrong sign | matches closed form |
| Paths for 1% Delta accuracy | ~3.2 million | ~41,000 (**78× fewer**) |

- The Black-Scholes Malliavin weights remain **exactly valid under Merton**, because the jumps are
  independent of the Brownian motion (proof in the report, Proposition 1).
- A perfectly tuned bump comes within 2× of Malliavin, but the best bump size depends on maturity:
  the 1-year optimum gives a **23× larger error** on a 1-month option. Malliavin needs no tuning.
- For a **smooth** call, bumping Delta is better (7× lower variance). Malliavin is the right tool
  for discontinuous payoffs and second-order Greeks.
- **Calibrated to 743 S&P 500 options** (Dec 16, 2026): 1.44 vol-point fit error vs 5.24 for flat
  Black-Scholes. Merton's skew flattens too fast at 3–6 months (a known limitation; Bates fixes it).
- **Neural pricer** trained on Monte Carlo prices + Malliavin Deltas: 0.33-cent price error on unseen
  inputs, 3× lower Delta error than price-only training, ~6,000× faster than Monte Carlo.
  (For digitals, the pathwise Delta is zero on every path, so Malliavin labels are what make
  differential training possible.)

![Bump size](figures/e3_bump_size.png)

## The idea in one line

Instead of differentiating the payoff (impossible at the digital's cliff), move the derivative onto
the Brownian motion:

    Delta = e^{-rT} E[ f(S_T) * W_T / (S0 * sigma * T) ]

## Project structure

```
cpp/        models.hpp (BS + Merton paths), greeks.hpp (bump + Malliavin), bindings.cpp
python/     closed_form.py, merton_calibration.py, neural_pricer.py
tests/      13 tests: closed forms, martingale, C++ = Python on same draws, MC vs truth, calibration
figures/    charts used in the report
report/     validation_report.tex / .pdf
day1_bs_digital.py, day2_run.py, day3_run.py, day4_experiments.py
```

## Run it

```bash
pip install numpy scipy matplotlib pybind11 pytest
python setup.py build_ext --inplace     # Windows: needs Microsoft C++ Build Tools
python -m pytest tests -q               # 13 passed
python day4_experiments.py              # all experiments + figures (~1 min)
python calibrate_spx.py                 # live SPX calibration (needs yfinance + internet)
python day7_neural_pricer.py            # neural pricer (needs torch, ~2 min)
```

## Status

- [x] Black-Scholes and Merton engines, bump and Malliavin Delta / Gamma / Vega
- [x] Closed-form benchmarks and automated tests
- [x] Experiments and validation report draft
- [x] Calibration of Merton to S&P 500 options
- [x] Neural-network pricer trained on prices and Malliavin Greeks
- [ ] Interactive app

*Author: Hanniel Kouamé — MMF, University of Toronto*
