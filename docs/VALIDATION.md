# Validation protocol

The project is built around controlled synthetic experiments. Every reported result should be interpreted relative to the data-generating process and the assumptions of the estimator.

## Deterministic correctness checks

1. **Data reconstruction:** verify numerically that y[t] - alpha - beta*x[t] equals the generated spread.
2. **Markov chain:** every transition probability is non-negative and each row sums to one.
3. **Stationarity constraints:** every true and estimated regime-specific AR coefficient lies strictly inside (-1, 1).
4. **HMM probabilities:** filtered and smoothed probabilities are non-negative and sum to one at every observation.
5. **Hedge ratio:** OLS recovers a known linear coefficient in a controlled test.
6. **Backtest timing:** rolling statistics use a one-observation shift and positions are delayed by one observation.
7. **Transaction costs:** net PnL equals gross PnL less non-negative transaction costs.

## Statistical experiments

- Fit the switching-AR model to a long simulated sample and compare estimated parameters with known parameters.
- Inspect regime classification against simulated latent states. Classification is affected by overlapping state-dependent distributions and should not be expected to be perfect.
- Run Engle-Granger tests on cointegrated and independent-random-walk samples.
- Report empirical rejection rates over repeated Monte Carlo samples. Under the null, compare the rejection rate with the nominal significance level. Under the alternative, report empirical power.
- Vary sample size, regime persistence, spread innovation variance, and the distance of each phi coefficient from one.
- Report uncertainty across replications instead of presenting a single simulation as conclusive evidence.

## Interpretation limits

Synthetic recovery validates code and estimator behavior when the assumed data-generating process is correct. It does not establish robustness to misspecification, structural breaks outside the simulated design, real-market microstructure, transaction costs, or future profitability.

A trading result on generated data is a property of the chosen simulator and policy. It is not evidence of live-market alpha.

## Reproducibility

All random generators use explicit seeds. The reference command writes:

- synthetic_pair.csv
- cointegration_monte_carlo.csv
- regime_diagnostics.png
- summary.json

The CI suite runs unit and integration checks on supported Python versions.
