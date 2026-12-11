"""Gaussian hidden Markov model for a regime-switching AR(1) spread."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class SwitchingARHMM:
    """Estimate regime-specific AR(1) dynamics with Baum-Welch EM.

    z[t] = phi[s[t]] * z[t-1] + epsilon[t],
    epsilon[t] | s[t]=k ~ Normal(0, sigma[k]**2).

    Regimes follow a first-order Markov chain. Estimated AR coefficients are
    constrained to (-1, 1), and states are ordered by phi to stabilize labels.
    """

    def __init__(
        self,
        n_regimes: int = 2,
        *,
        max_iter: int = 300,
        tol: float = 1e-7,
        variance_floor: float = 1e-8,
    ) -> None:
        if n_regimes < 1 or max_iter < 1:
            raise ValueError("n_regimes and max_iter must be positive")
        if tol <= 0.0 or variance_floor <= 0.0:
            raise ValueError("tol and variance_floor must be positive")
        self.n_regimes = int(n_regimes)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.variance_floor = float(variance_floor)

    @staticmethod
    def _validate_spread(spread: np.ndarray) -> np.ndarray:
        values = np.asarray(spread, dtype=float)
        if values.ndim != 1 or len(values) < 100:
            raise ValueError("spread must be one-dimensional with at least 100 observations")
        if not np.isfinite(values).all():
            raise ValueError("spread contains non-finite values")
        return values

    def _log_emissions(self, spread: np.ndarray) -> np.ndarray:
        previous = spread[:-1, None]
        current = spread[1:, None]
        means = previous * self.phi_[None, :]
        variances = self.sigma_[None, :] ** 2
        return -0.5 * (
            np.log(2.0 * np.pi * variances)
            + ((current - means) ** 2) / variances
        )

    def _forward_backward(
        self,
        log_emissions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        n_obs, n_states = log_emissions.shape
        log_transition = np.log(np.clip(self.transition_matrix_, 1e-300, 1.0))
        log_initial = np.log(np.clip(self.initial_probabilities_, 1e-300, 1.0))
        log_alpha = np.empty((n_obs, n_states), dtype=float)
        scales = np.empty(n_obs, dtype=float)

        first = log_initial + log_emissions[0]
        scales[0] = logsumexp(first)
        log_alpha[0] = first - scales[0]
        for t in range(1, n_obs):
            current = log_emissions[t] + logsumexp(
                log_alpha[t - 1][:, None] + log_transition, axis=0
            )
            scales[t] = logsumexp(current)
            log_alpha[t] = current - scales[t]

        log_beta = np.zeros((n_obs, n_states), dtype=float)
        for t in range(n_obs - 2, -1, -1):
            log_beta[t] = (
                logsumexp(
                    log_transition
                    + log_emissions[t + 1][None, :]
                    + log_beta[t + 1][None, :],
                    axis=1,
                )
                - scales[t + 1]
            )

        log_gamma = log_alpha + log_beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)

        xi = np.empty((max(n_obs - 1, 0), n_states, n_states), dtype=float)
        for t in range(n_obs - 1):
            log_xi = (
                log_alpha[t][:, None]
                + log_transition
                + log_emissions[t + 1][None, :]
                + log_beta[t + 1][None, :]
            )
            log_xi -= logsumexp(log_xi)
            xi[t] = np.exp(log_xi)
        return gamma, xi, float(scales.sum())

    def fit(self, spread: np.ndarray) -> "SwitchingARHMM":
        """Fit parameters by deterministic Baum-Welch maximum likelihood."""
        values = self._validate_spread(spread)
        base_scale = max(float(np.std(np.diff(values))), np.sqrt(self.variance_floor))
        self.phi_ = (
            np.array([0.65])
            if self.n_regimes == 1
            else np.linspace(0.35, 0.90, self.n_regimes)
        )
        self.sigma_ = np.full(self.n_regimes, max(0.75 * base_scale, 0.01))
        self.transition_matrix_ = np.full(
            (self.n_regimes, self.n_regimes),
            0.05 / max(self.n_regimes - 1, 1),
        )
        np.fill_diagonal(self.transition_matrix_, 0.95)
        self.initial_probabilities_ = np.full(
            self.n_regimes, 1.0 / self.n_regimes
        )

        self.log_likelihood_history_: list[float] = []
        previous_likelihood: float | None = None
        previous_spread = values[:-1]
        current_spread = values[1:]

        for _ in range(self.max_iter):
            gamma, xi, likelihood = self._forward_backward(self._log_emissions(values))
            self.log_likelihood_history_.append(likelihood)

            updated_phi = np.empty(self.n_regimes)
            updated_sigma = np.empty(self.n_regimes)
            for state in range(self.n_regimes):
                weights = gamma[:, state]
                denominator = float(np.sum(weights * previous_spread**2))
                numerator = float(np.sum(weights * previous_spread * current_spread))
                estimate = (
                    numerator / denominator
                    if denominator > self.variance_floor
                    else self.phi_[state]
                )
                updated_phi[state] = np.clip(estimate, -0.995, 0.995)
                errors = current_spread - updated_phi[state] * previous_spread
                variance = float(
                    np.sum(weights * errors**2) / max(np.sum(weights), 1e-12)
                )
                updated_sigma[state] = np.sqrt(max(variance, self.variance_floor))

            counts = xi.sum(axis=0) + 1e-10
            updated_transition = counts / counts.sum(axis=1, keepdims=True)
            updated_initial = np.maximum(gamma[0], 1e-10)
            updated_initial /= updated_initial.sum()

            order = np.argsort(updated_phi)
            self.phi_ = updated_phi[order]
            self.sigma_ = updated_sigma[order]
            self.transition_matrix_ = updated_transition[np.ix_(order, order)]
            self.initial_probabilities_ = updated_initial[order]
            self.transition_matrix_ /= self.transition_matrix_.sum(axis=1, keepdims=True)
            self.initial_probabilities_ /= self.initial_probabilities_.sum()

            if previous_likelihood is not None:
                improvement = likelihood - previous_likelihood
                if abs(improvement) <= self.tol * (1.0 + abs(previous_likelihood)):
                    break
            previous_likelihood = likelihood

        gamma, _, final_likelihood = self._forward_backward(self._log_emissions(values))
        self.smoothed_probabilities_ = np.vstack(
            (self.initial_probabilities_[None, :], gamma)
        )
        self.log_likelihood_ = final_likelihood
        self.filtered_probabilities_ = self.predict_proba(values)
        return self

    def predict_proba(self, spread: np.ndarray) -> np.ndarray:
        """Return filtered probabilities; no observation after t is used at t."""
        if not hasattr(self, "phi_"):
            raise RuntimeError("fit must be called before predict_proba")
        values = self._validate_spread(spread)
        probabilities = np.empty((len(values), self.n_regimes), dtype=float)
        probabilities[0] = self.initial_probabilities_
        for t in range(1, len(values)):
            predicted = np.clip(
                probabilities[t - 1] @ self.transition_matrix_, 1e-300, 1.0
            )
            previous, current = values[t - 1], values[t]
            log_emission = -0.5 * (
                np.log(2.0 * np.pi * self.sigma_**2)
                + ((current - self.phi_ * previous) ** 2) / self.sigma_**2
            )
            log_posterior = np.log(predicted) + log_emission
            log_posterior -= logsumexp(log_posterior)
            probabilities[t] = np.exp(log_posterior)
        return probabilities

    def predict_regime(self, spread: np.ndarray) -> np.ndarray:
        """Return the most likely filtered regime at each time."""
        return np.argmax(self.predict_proba(spread), axis=1)
