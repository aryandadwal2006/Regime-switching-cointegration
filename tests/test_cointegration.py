import numpy as np

from regime_switching_cointegration.cointegration import (
    engle_granger_test,
    estimate_hedge_ratio,
    johansen_test,
)
from regime_switching_cointegration.synthetic import (
    simulate_cointegrated_pair,
    simulate_noncointegrated_pair,
)


def test_engle_granger_detects_controlled_cointegration():
    frame = simulate_cointegrated_pair(
        n=4_000,
        beta=1.4,
        phi=(0.4, 0.9),
        spread_sigma=(0.15, 0.20),
        seed=19,
    )
    result = engle_granger_test(frame["y"].to_numpy(), frame["x"].to_numpy())
    assert result.pvalue < 0.05
    assert abs(result.hedge_ratio - 1.4) < 0.15


def test_hedge_ratio_recovers_known_linear_relation():
    rng = np.random.default_rng(8)
    x = np.cumsum(rng.normal(size=1_000))
    noise = rng.normal(scale=0.1, size=1_000)
    y = 0.3 + 2.1 * x + noise
    alpha, beta, residuals = estimate_hedge_ratio(y, x)
    assert abs(alpha - 0.3) < 0.05
    assert abs(beta - 2.1) < 0.01
    assert np.std(residuals) < 0.12


def test_engle_granger_returns_finite_null_result():
    frame = simulate_noncointegrated_pair(n=1_500, seed=4)
    result = engle_granger_test(frame["y"].to_numpy(), frame["x"].to_numpy())
    assert np.isfinite(result.statistic)
    assert 0.0 <= result.pvalue <= 1.0


def test_johansen_result_has_two_rank_statistics():
    frame = simulate_cointegrated_pair(n=1_500, seed=5)
    result = johansen_test(frame["y"].to_numpy(), frame["x"].to_numpy())
    assert len(result.trace_statistics) == 2
    assert len(result.max_eigen_statistics) == 2
    assert 0 <= result.trace_rank_95 <= 2
