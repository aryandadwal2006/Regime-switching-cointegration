"""A deliberately simple, cost-aware spread mean-reversion diagnostic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    positions: pd.Series
    zscore: pd.Series
    gross_pnl: pd.Series
    transaction_costs: pd.Series
    net_pnl: pd.Series
    cumulative_pnl: pd.Series
    metrics: dict[str, float]


def backtest_mean_reversion(
    spread: pd.Series | np.ndarray,
    *,
    hedge_ratio: float = 1.0,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    lookback: int = 100,
    transaction_cost_bps: float = 2.0,
    annualization: int = 252,
    strong_regime_probability: np.ndarray | None = None,
    minimum_strong_probability: float = 0.5,
) -> BacktestResult:
    """Backtest a threshold strategy with one-period execution delay.

    Rolling statistics are shifted by one observation. A decision at t is held
    for the t-to-t+1 spread change. Costs are charged on executed exposure
    changes. PnL is in log-spread units per unit exposure, not portfolio returns.
    """
    values = np.asarray(spread, dtype=float)
    if values.ndim != 1 or len(values) < lookback + 3:
        raise ValueError("spread must be one-dimensional and longer than lookback + 2")
    if not np.isfinite(values).all():
        raise ValueError("spread contains non-finite values")
    if lookback < 10 or entry_z <= exit_z or exit_z < 0.0:
        raise ValueError("require lookback >= 10 and entry_z > exit_z >= 0")
    if transaction_cost_bps < 0.0 or annualization <= 0:
        raise ValueError("cost must be non-negative and annualization positive")
    if not 0.0 <= minimum_strong_probability <= 1.0:
        raise ValueError("minimum_strong_probability must be in [0, 1]")

    if strong_regime_probability is None:
        regime_probability = np.ones(len(values))
    else:
        regime_probability = np.asarray(strong_regime_probability, dtype=float)
        if regime_probability.shape != values.shape:
            raise ValueError("strong_regime_probability must match spread length")
        if not np.isfinite(regime_probability).all() or np.any(
            (regime_probability < 0.0) | (regime_probability > 1.0)
        ):
            raise ValueError("regime probabilities must be finite and in [0, 1]")

    series = pd.Series(values)
    mean = series.rolling(lookback, min_periods=lookback).mean().shift(1)
    std = series.rolling(lookback, min_periods=lookback).std(ddof=1).shift(1)
    zscore = ((series - mean) / std.replace(0.0, np.nan)).to_numpy()

    positions = np.zeros(len(values))
    position = 0.0
    for t, z_value in enumerate(zscore):
        if not np.isfinite(z_value):
            positions[t] = position
            continue
        if regime_probability[t] < minimum_strong_probability:
            position = 0.0
        elif position == 0.0:
            if z_value >= entry_z:
                position = -1.0
            elif z_value <= -entry_z:
                position = 1.0
        elif position > 0.0 and z_value >= -exit_z:
            position = 0.0
        elif position < 0.0 and z_value <= exit_z:
            position = 0.0
        positions[t] = position

    executed_positions = np.zeros(len(values))
    executed_positions[1:] = positions[:-1]
    changes = np.diff(values, prepend=values[0])
    gross = executed_positions * changes
    turnover = np.abs(np.diff(executed_positions, prepend=0.0))
    unit_cost = transaction_cost_bps * 1e-4 * (1.0 + abs(hedge_ratio))
    costs = turnover * unit_cost
    net = gross - costs
    cumulative = np.cumsum(net)

    volatility = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    sharpe = (
        float(np.sqrt(annualization) * np.mean(net) / volatility)
        if volatility > 0.0
        else 0.0
    )
    peak = np.maximum.accumulate(np.r_[0.0, cumulative])[1:]
    entries = int(
        np.sum((positions != 0.0) & (np.r_[0.0, positions[:-1]] == 0.0))
    )
    metrics = {
        "gross_pnl": float(gross.sum()),
        "transaction_costs": float(costs.sum()),
        "net_pnl": float(net.sum()),
        "sharpe": sharpe,
        "max_drawdown": float(np.min(cumulative - peak)),
        "turnover": float(turnover.sum()),
        "entries": float(entries),
        "active_fraction": float(np.mean(executed_positions != 0.0)),
    }
    index = pd.RangeIndex(len(values), name="time")
    return BacktestResult(
        positions=pd.Series(positions, index=index, name="position"),
        zscore=pd.Series(zscore, index=index, name="zscore"),
        gross_pnl=pd.Series(gross, index=index, name="gross_pnl"),
        transaction_costs=pd.Series(costs, index=index, name="transaction_costs"),
        net_pnl=pd.Series(net, index=index, name="net_pnl"),
        cumulative_pnl=pd.Series(cumulative, index=index, name="cumulative_pnl"),
        metrics=metrics,
    )
