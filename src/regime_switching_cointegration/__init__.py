"""Regime-switching cointegration research toolkit."""

from .backtest import BacktestResult, backtest_mean_reversion
from .cointegration import (
    EngleGrangerResult,
    JohansenResult,
    engle_granger_test,
    estimate_hedge_ratio,
    johansen_test,
)
from .hmm import SwitchingARHMM
from .synthetic import simulate_cointegrated_pair, simulate_noncointegrated_pair

__all__ = [
    "BacktestResult",
    "EngleGrangerResult",
    "JohansenResult",
    "SwitchingARHMM",
    "backtest_mean_reversion",
    "engle_granger_test",
    "estimate_hedge_ratio",
    "johansen_test",
    "simulate_cointegrated_pair",
    "simulate_noncointegrated_pair",
]
__version__ = "1.0.0"
