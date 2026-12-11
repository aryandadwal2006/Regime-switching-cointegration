import numpy as np

from regime_switching_cointegration.backtest import backtest_mean_reversion


def test_backtest_charges_costs_and_respects_warmup():
    rng = np.random.default_rng(21)
    spread = np.zeros(1_000)
    for t in range(1, len(spread)):
        spread[t] = 0.85 * spread[t - 1] + rng.normal(scale=0.8)

    result = backtest_mean_reversion(
        spread,
        lookback=40,
        transaction_cost_bps=5.0,
    )
    assert result.zscore.iloc[:40].isna().all()
    assert result.metrics["transaction_costs"] >= 0.0
    assert np.isclose(
        result.metrics["net_pnl"],
        result.metrics["gross_pnl"] - result.metrics["transaction_costs"],
    )


def test_backtest_validates_regime_probabilities():
    spread = np.random.default_rng(2).normal(size=200)
    invalid = np.full(200, 1.2)
    try:
        backtest_mean_reversion(
            spread,
            lookback=20,
            strong_regime_probability=invalid,
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid probabilities")
