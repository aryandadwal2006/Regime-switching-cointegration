# Regime-Switching Cointegration

A reproducible quantitative-finance research implementation for cointegrated series whose spread dynamics change across latent Markov regimes.

The repository is self-contained. It generates synthetic data with known parameters, estimates classical cointegration models, fits a switching autoregression with Baum-Welch EM, and evaluates a simple cost-aware mean-reversion diagnostic.

It does not download market data and does not claim that a strategy is profitable in live markets.

## Research question

Can a latent Markov model distinguish strong and weak mean-reversion regimes in a cointegrated pair, and how does regime uncertainty affect a simple spread-trading rule?

## Model

The common stochastic trend is:

\[
x_t=x_{t-1}+\eta_t.
\]

The latent state \(s_t\) is a finite-state Markov chain. The spread follows:

\[
z_t=\phi_{s_t}z_{t-1}+\epsilon_t,\qquad
\epsilon_t\mid s_t=k\sim\mathcal{N}(0,\sigma_k^2).
\]

The second series is:

\[
y_t=\alpha+\beta x_t+z_t.
\]

The simulator constrains \(|\phi_k|<1\), so the spread is stationary under the model assumptions. The generated latent state and true parameters are retained for controlled recovery tests.

## Included methods

- Synthetic cointegrated and independent-random-walk generators.
- OLS hedge-ratio estimation.
- Engle-Granger two-step cointegration test with cointegration-specific MacKinnon inference.
- Johansen trace and maximum-eigenvalue tests.
- Gaussian switching-AR HMM estimated with Baum-Welch EM.
- Filtered regime probabilities suitable for sequential decisions.
- A threshold mean-reversion diagnostic with delayed execution and transaction costs.
- Monte Carlo rejection-rate experiments under cointegrated and non-cointegrated DGPs.

## Installation

Python 3.10 or later is required.

~~~bash
git clone https://github.com/aryandadwal2006/Regime-switching-cointegration.git
cd Regime-switching-cointegration
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
~~~

On Windows, activate the environment with .venv\Scripts\activate.

## Run the reference experiment

~~~bash
rscoin experiment --output results --n 8000 --seed 42 --replications 100
~~~

Or run directly from the source tree:

~~~bash
python -m regime_switching_cointegration.cli experiment --output results
~~~

The command writes synthetic observations, Monte Carlo results, a diagnostic plot, and a JSON summary.

To run only the cointegration Monte Carlo experiment:

~~~bash
rscoin monte-carlo --output results --n 1500 --replications 100 --seed 2026
~~~

## Run tests

~~~bash
pytest
~~~

## Project layout

~~~text
.
├── docs/
│   ├── MODEL.md
│   └── VALIDATION.md
├── src/
│   └── regime_switching_cointegration/
│       ├── backtest.py
│       ├── cli.py
│       ├── cointegration.py
│       ├── experiments.py
│       ├── hmm.py
│       └── synthetic.py
├── tests/
│   ├── test_backtest.py
│   ├── test_cointegration.py
│   ├── test_experiments.py
│   ├── test_hmm.py
│   └── test_synthetic.py
└── pyproject.toml
~~~

## References

1. Engle, R. F. and Granger, C. W. J. (1987). Co-integration and Error Correction: Representation, Estimation, and Testing. Econometrica, 55(2), 251–276.
2. Johansen, S. (1991). Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian Vector Autoregressive Models. Econometrica, 59(6), 1551–1580.
3. Hamilton, J. D. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle. Econometrica, 57(2), 357–384.
4. Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006). Pairs Trading: Performance of a Relative-Value Arbitrage Rule. Review of Financial Studies, 19(3), 797–827.

## Scope and limitations

This is a model-based research implementation, not a production trading system. Synthetic data makes parameter recovery and statistical tests reproducible. It cannot establish that estimated relationships persist in live markets.

The switching-AR model assumes a fixed cointegrating vector and regime-dependent spread persistence and volatility. It does not estimate a regime-dependent hedge ratio. The backtest is a simplified spread-return diagnostic and omits order-book execution, market impact, financing, borrow availability, and portfolio capacity.

See docs/MODEL.md and docs/VALIDATION.md for the equations and validation protocol.
