"""Reproducible reference experiments and Monte Carlo diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import backtest_mean_reversion
from .cointegration import engle_granger_test, estimate_hedge_ratio, johansen_test
from .hmm import SwitchingARHMM
from .synthetic import simulate_cointegrated_pair, simulate_noncointegrated_pair


def run_cointegration_monte_carlo(
    *,
    replications: int = 100,
    n: int = 1_500,
    seed: int = 2026,
    significance: float = 0.05,
) -> pd.DataFrame:
    """Estimate Engle-Granger rejection rates under cointegrated and null DGPs."""
    if replications < 1 or n < 100:
        raise ValueError("replications must be positive and n must be at least 100")
    if not 0.0 < significance < 1.0:
        raise ValueError("significance must be between zero and one")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str | bool]] = []
    for replication in range(replications):
        coin_seed = int(rng.integers(0, 2**32 - 1))
        null_seed = int(rng.integers(0, 2**32 - 1))
        cointegrated = simulate_cointegrated_pair(
            n=n,
            beta=1.2,
            phi=(0.50, 0.94),
            spread_sigma=(0.20, 0.25),
            seed=coin_seed,
        )
        coin_result = engle_granger_test(
            cointegrated["y"].to_numpy(), cointegrated["x"].to_numpy()
        )
        rows.append(
            {
                "replication": replication,
                "dgp": "cointegrated",
                "pvalue": coin_result.pvalue,
                "rejected": bool(coin_result.pvalue < significance),
            }
        )
        null_pair = simulate_noncointegrated_pair(n=n, seed=null_seed)
        null_result = engle_granger_test(
            null_pair["y"].to_numpy(), null_pair["x"].to_numpy()
        )
        rows.append(
            {
                "replication": replication,
                "dgp": "independent_random_walks",
                "pvalue": null_result.pvalue,
                "rejected": bool(null_result.pvalue < significance),
            }
        )
    return pd.DataFrame(rows)


def _save_diagnostics(
    frame: pd.DataFrame,
    residuals: np.ndarray,
    filtered_probabilities: np.ndarray,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(frame.index, frame["x"], label="x", linewidth=0.8)
    axes[0].plot(frame.index, frame["y"], label="y", linewidth=0.8)
    axes[0].set_title("Synthetic I(1) series")
    axes[0].legend(loc="upper left")
    axes[1].plot(frame.index, residuals, linewidth=0.7)
    axes[1].set_title("Estimated cointegrating residual")
    axes[2].plot(
        frame.index,
        filtered_probabilities[:, 0],
        linewidth=0.8,
        label="Filtered P(strong mean reversion)",
    )
    axes[2].step(
        frame.index,
        frame["true_regime"].to_numpy(),
        where="post",
        alpha=0.35,
        label="True regime (simulation only)",
    )
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_title("Filtered regime probability and simulated state")
    axes[2].legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_reference_experiment(
    output_dir: str | Path = "results",
    *,
    n: int = 8_000,
    seed: int = 42,
    monte_carlo_replications: int = 100,
) -> dict[str, object]:
    """Run the end-to-end experiment with a training/test split."""
    if n < 1_000:
        raise ValueError("n must be at least 1,000")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    frame = simulate_cointegrated_pair(n=n, seed=seed)
    split = int(0.70 * n)
    train_x = frame["x"].to_numpy()[:split]
    train_y = frame["y"].to_numpy()[:split]
    alpha, beta, _ = estimate_hedge_ratio(train_y, train_x)
    residuals = frame["y"].to_numpy() - (alpha + beta * frame["x"].to_numpy())

    eg = engle_granger_test(train_y, train_x)
    johansen = johansen_test(train_y, train_x)
    model = SwitchingARHMM(n_regimes=2, max_iter=300, tol=1e-7).fit(
        residuals[:split]
    )
    filtered = model.predict_proba(residuals)
    predicted_regime = np.argmax(filtered, axis=1)
    true_regime = frame["true_regime"].to_numpy()
    test_accuracy = float(np.mean(predicted_regime[split:] == true_regime[split:]))

    test_backtest = backtest_mean_reversion(
        residuals[split - 100 :],
        hedge_ratio=beta,
        strong_regime_probability=filtered[split - 100 :, 0],
    )
    monte_carlo = run_cointegration_monte_carlo(
        replications=monte_carlo_replications,
        n=1_500,
        seed=seed + 1,
    )
    rejection_rates = (
        monte_carlo.groupby("dgp")["rejected"].mean().astype(float).to_dict()
    )

    frame.to_csv(output / "synthetic_pair.csv", index=True)
    monte_carlo.to_csv(output / "cointegration_monte_carlo.csv", index=False)
    _save_diagnostics(frame, residuals, filtered, output / "regime_diagnostics.png")

    summary: dict[str, object] = {
        "observations": int(n),
        "training_observations": int(split),
        "test_observations": int(n - split),
        "true_beta": float(frame.attrs["parameters"]["beta"]),
        "estimated_beta": float(beta),
        "estimated_intercept": float(alpha),
        "engle_granger": {
            "statistic": eg.statistic,
            "pvalue": eg.pvalue,
            "critical_values": list(eg.critical_values),
        },
        "johansen": {
            "trace_statistics": list(johansen.trace_statistics),
            "trace_critical_values_95": list(johansen.trace_critical_values_95),
            "trace_rank_95": johansen.trace_rank_95,
        },
        "true_phi": list(frame.attrs["parameters"]["phi"]),
        "estimated_phi": model.phi_.tolist(),
        "estimated_sigma": model.sigma_.tolist(),
        "estimated_transition_matrix": model.transition_matrix_.tolist(),
        "test_regime_classification_accuracy": test_accuracy,
        "monte_carlo_rejection_rates": rejection_rates,
        "test_period_synthetic_backtest": test_backtest.metrics,
        "interpretation": (
            "All results are generated from a known synthetic process. They validate "
            "implementation and controlled-model behavior, not live-market profitability."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary
