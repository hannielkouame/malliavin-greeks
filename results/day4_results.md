# Day 4 results

## E1. Variance per path: bump (h_spot = 0.1, h_vol = 0.01) vs Malliavin, 1,000,000 paths

| Model | Greek | Bump var/path | Malliavin var/path | Ratio |
|---|---|---|---|---|
| Black-Scholes | delta | 0.0932 | 0.000805 | 116x |
| Black-Scholes | gamma | 37.4 | 5.14e-06 | 7,276,385x |
| Black-Scholes | vega | 23.1 | 20.6 | 1x |
| Merton | delta | 0.0741 | 0.000894 | 83x |
| Merton | gamma | 29.8 | 5.04e-06 | 5,902,191x |
| Merton | vega | 43.3 | 20.2 | 2x |

## E2. RMSE of digital Delta vs number of paths (Merton, 100 runs per point, bump h = 0.1)

| Paths | RMSE bump | RMSE Malliavin | Relative error Malliavin |
|---|---|---|---|
| 1,000 | 9.03e-03 | 1.02e-03 | 6.75% |
| 3,000 | 4.82e-03 | 5.30e-04 | 3.52% |
| 10,000 | 2.41e-03 | 3.36e-04 | 2.23% |
| 30,000 | 1.56e-03 | 1.87e-04 | 1.24% |
| 100,000 | 8.71e-04 | 8.89e-05 | 0.59% |
| 300,000 | 5.23e-04 | 5.14e-05 | 0.34% |
| 1,000,000 | 2.52e-04 | 2.93e-05 | 0.19% |

Paths needed for 1% error: bump ~3,156,945, Malliavin ~40,655 (78x fewer)

## E3. Bump size h: bias and noise (Merton digital Delta, 100,000 paths x 60 runs)

### Maturity 1 year (true Delta = 0.01508)

| h | abs bias | std | RMSE |
|---|---|---|---|
| 0.001 | 6.02e-04 | 7.12e-03 | 7.08e-03 |
| 0.003 | 3.95e-04 | 5.41e-03 | 5.38e-03 |
| 0.01 | 3.65e-05 | 2.82e-03 | 2.79e-03 |
| 0.03 | 4.44e-05 | 1.42e-03 | 1.41e-03 |
| 0.1 | 1.42e-04 | 8.56e-04 | 8.61e-04 |
| 0.3 | 6.03e-05 | 5.36e-04 | 5.35e-04 |
| 1.0 | 1.38e-06 | 2.52e-04 | 2.50e-04 |
| 3.0 | 3.36e-05 | 1.37e-04 | 1.40e-04 |
| 5.0 | 7.46e-05 | 1.13e-04 | 1.34e-04 |

Best bump h = 5.0 with RMSE 1.34e-04; Malliavin RMSE 8.49e-05 (1.6x lower than the best bump)

### Maturity 1 month (true Delta = 0.06447)

| h | abs bias | std | RMSE |
|---|---|---|---|
| 0.001 | 2.30e-03 | 1.82e-02 | 1.82e-02 |
| 0.003 | 1.74e-03 | 1.03e-02 | 1.03e-02 |
| 0.01 | 8.08e-04 | 5.60e-03 | 5.61e-03 |
| 0.03 | 3.26e-04 | 3.54e-03 | 3.53e-03 |
| 0.1 | 3.66e-06 | 2.03e-03 | 2.01e-03 |
| 0.3 | 4.93e-06 | 1.02e-03 | 1.01e-03 |
| 1.0 | 3.05e-04 | 4.93e-04 | 5.76e-04 |
| 3.0 | 2.63e-03 | 2.58e-04 | 2.64e-03 |
| 5.0 | 6.83e-03 | 1.40e-04 | 6.83e-03 |

Best bump h = 1.0 with RMSE 5.76e-04; Malliavin RMSE 2.99e-04 (1.9x lower than the best bump)


## E4. Smooth call vs digital (Merton, 1,000,000 paths, bump h = 0.1)

| Payoff | Greek | Bump var/path | Malliavin var/path | Ratio |
|---|---|---|---|---|
| Digital | delta | 0.0744 | 0.000891 | 83.54x |
| Digital | gamma | 29.9 | 5.05e-06 | 5,913,917.47x |
| Call | delta | 0.375 | 2.58 | 0.15x |
| Call | gamma | 0.0974 | 0.0213 | 4.57x |

Ratio < 1 means the bump is BETTER than Malliavin for that payoff.

## E5. Timing, Merton, 1,000,000 paths

C++ (price + 6 Greek estimators, 5 terminal prices per path, 1 thread): 0.16 s
NumPy (price + Malliavin Delta only): 0.09 s
Honest reading: for this simple terminal payoff, vectorised NumPy is as fast. C++ pays off for path-dependent payoffs and when multithreaded.
