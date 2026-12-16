# Day 7 results: neural pricer

Monte Carlo label noise (10,000 paths): price 0.0041, S0*Delta 0.0617 (RMSE)

## N1-N2. Test accuracy vs closed form (2,000 unseen points)

Delta is reported as S0 x Delta (sensitivity to a 100% move in log-spot).

| Training points | Labels used | Price RMSE | Price max error | Delta RMSE | Delta max error |
|---|---|---|---|---|---|
| 1,000 | price only | 0.0137 | 0.1587 | 0.2111 | 3.1325 |
| 1,000 | price + Malliavin Delta | 0.0095 | 0.0475 | 0.1120 | 1.9497 |
| 10,000 | price only | 0.0060 | 0.0578 | 0.1209 | 1.8646 |
| 10,000 | price + Malliavin Delta | 0.0033 | 0.0303 | 0.0417 | 0.8578 |

Best model (10,000 points, differential): price within 0.33 cents RMSE on a $1 digital, Delta RMSE 0.0417.

## N3. Where the network is least accurate (Delta RMSE by bucket)

Worst bucket: maturity 0.10-0.25 years, OTM (Delta RMSE 0.1264 vs 0.0417 overall).
Short-dated digitals near the strike have the sharpest Delta, so they are hardest to learn.
Outside the training ranges (e.g. T < 0.1 or sigma > 0.35) the network is not valid.

## N4. Speed for 2,000 (price, Delta) evaluations

| Method | Time | vs network |
|---|---|---|
| Neural network (batch) | 2.2 ms | 1x |
| Closed form (Python loop) | 2395 ms | 1,089x slower |
| Monte Carlo, 100,000 paths each (C++) | 16.4 s | 7,472x slower |

The Merton digital has a closed form, so here the network is a proof of concept: the same method applies to products with no closed form (barriers, baskets), where Monte Carlo is the only alternative.
