"""Synthetic data-generating processes with known cointegration ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_markov_inputs(
    transition_matrix: np.ndarray,
    initial_probabilities: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    transition = np.asarray(transition_matrix, dtype=float)
    if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
        raise ValueError("transition_matrix must be square")
    if transition.shape[0] < 1 or np.any(transition < 0.0):
        raise ValueError("transition_matrix must contain non-negative probabilities")
    if not np.allclose(transition.sum(axis=1), 1.0, atol=1e-10):
        raise ValueError("each transition-matrix row must sum to one")

    n_regimes = transition.shape[0]
    if initial_probabilities is None:
        initial = np.full(n_regimes, 1.0 / n_regimes)
    else:
        initial = np.asarray(initial_probabilities, dtype=float)
        if initial.shape != (n_regimes,) or np.any(initial < 0.0):
            raise ValueError("initial_probabilities has an invalid shape or negative values")
        if not np.isclose(initial.sum(), 1.0, atol=1e-10):
            raise ValueError("initial_probabilities must sum to one")
    return transition, initial


def simulate_cointegrated_pair(
    n: int = 8_000,
    *,
    beta: float = 1.25,
    alpha: float = 0.5,
    phi: tuple[float, ...] = (0.45, 0.96),
    spread_sigma: tuple[float, ...] = (0.22, 0.22),
    transition_matrix: tuple[tuple[float, ...], ...] = (
        (0.985, 0.015),
        (0.080, 0.920),
    ),
    initial_probabilities: tuple[float, ...] | None = None,
    x_drift: float = 0.0,
    x_sigma: float = 0.01,
    burn_in: int = 500,
    seed: int = 7,
) -> pd.DataFrame:
    """Generate an I(1) pair with a stationary, regime-switching AR(1) spread.

    x[t] = x[t-1] + eta[t]
    z[t] = phi[state[t]] * z[t-1] + epsilon[t]
    y[t] = alpha + beta*x[t] + z[t]

    The returned true_regime column is for controlled simulation tests only.
    """
    if n < 50:
        raise ValueError("n must be at least 50")
    if burn_in < 0 or x_sigma <= 0.0:
        raise ValueError("burn_in must be non-negative and x_sigma positive")

    phi_array = np.asarray(phi, dtype=float)
    sigma_array = np.asarray(spread_sigma, dtype=float)
    if phi_array.ndim != 1 or len(phi_array) == 0:
        raise ValueError("phi must contain at least one regime")
    if sigma_array.shape != phi_array.shape:
        raise ValueError("spread_sigma must have the same length as phi")
    if np.any(np.abs(phi_array) >= 1.0):
        raise ValueError("all regime-specific AR coefficients must satisfy |phi| < 1")
    if np.any(sigma_array <= 0.0):
        raise ValueError("all spread standard deviations must be positive")

    transition, initial = _validate_markov_inputs(
        np.asarray(transition_matrix, dtype=float),
        None if initial_probabilities is None else np.asarray(initial_probabilities, dtype=float),
    )
    if transition.shape[0] != len(phi_array):
        raise ValueError("the number of regimes must match phi and spread_sigma")

    rng = np.random.default_rng(seed)
    total = n + burn_in
    states = np.empty(total, dtype=int)
    states[0] = rng.choice(len(phi_array), p=initial)
    for t in range(1, total):
        states[t] = rng.choice(len(phi_array), p=transition[states[t - 1]])

    x = np.cumsum(x_drift + rng.normal(0.0, x_sigma, size=total))
    spread = np.zeros(total, dtype=float)
    innovations = rng.normal(size=total)
    for t in range(1, total):
        state = states[t]
        spread[t] = phi_array[state] * spread[t - 1] + sigma_array[state] * innovations[t]

    y = alpha + beta * x + spread
    start = burn_in
    frame = pd.DataFrame(
        {
            "x": x[start:],
            "y": y[start:],
            "spread": spread[start:],
            "true_regime": states[start:],
        }
    )
    frame.index.name = "time"
    frame.attrs["parameters"] = {
        "alpha": float(alpha),
        "beta": float(beta),
        "phi": phi_array.tolist(),
        "spread_sigma": sigma_array.tolist(),
        "transition_matrix": transition.tolist(),
        "initial_probabilities": initial.tolist(),
        "x_drift": float(x_drift),
        "x_sigma": float(x_sigma),
        "seed": int(seed),
    }
    return frame


def simulate_noncointegrated_pair(
    n: int = 2_000,
    *,
    x_sigma: float = 0.01,
    y_sigma: float = 0.01,
    seed: int = 17,
) -> pd.DataFrame:
    """Generate two independent random walks for cointegration-test nulls."""
    if n < 50:
        raise ValueError("n must be at least 50")
    if x_sigma <= 0.0 or y_sigma <= 0.0:
        raise ValueError("innovation standard deviations must be positive")
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0.0, x_sigma, size=n))
    y = np.cumsum(rng.normal(0.0, y_sigma, size=n))
    frame = pd.DataFrame({"x": x, "y": y})
    frame.index.name = "time"
    return frame
