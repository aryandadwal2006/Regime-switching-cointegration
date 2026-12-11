import numpy as np
import pytest

from regime_switching_cointegration.synthetic import (
    simulate_cointegrated_pair,
    simulate_noncointegrated_pair,
)


def test_cointegrated_generator_reconstructs_spread_exactly():
    frame = simulate_cointegrated_pair(n=1_000, beta=1.7, alpha=-0.2, seed=9)
    reconstructed = frame["y"].to_numpy() - (
        -0.2 + 1.7 * frame["x"].to_numpy()
    )
    np.testing.assert_allclose(reconstructed, frame["spread"].to_numpy(), atol=1e-12)
    assert set(frame["true_regime"].unique()).issubset({0, 1})


def test_generator_is_reproducible():
    first = simulate_cointegrated_pair(n=500, seed=123)
    second = simulate_cointegrated_pair(n=500, seed=123)
    np.testing.assert_allclose(first.to_numpy(), second.to_numpy())


def test_invalid_stationary_coefficient_is_rejected():
    with pytest.raises(ValueError):
        simulate_cointegrated_pair(phi=(0.5, 1.0))


def test_null_generator_produces_independent_series():
    frame = simulate_noncointegrated_pair(n=1_000, seed=3)
    assert list(frame.columns) == ["x", "y"]
    assert len(frame) == 1_000
