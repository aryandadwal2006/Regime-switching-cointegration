"""Classical cointegration tests and hedge-ratio estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def _as_finite_vector(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if len(array) < 50:
        raise ValueError(f"{name} must contain at least 50 observations")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def estimate_hedge_ratio(
    y: np.ndarray,
    x: np.ndarray,
    *,
    trend: str = "c",
) -> tuple[float, float, np.ndarray]:
    """Estimate y = intercept + beta*x + residual by ordinary least squares."""
    y_array = _as_finite_vector(y, "y")
    x_array = _as_finite_vector(x, "x")
    if len(y_array) != len(x_array):
        raise ValueError("x and y must have equal lengths")
    if trend not in {"c", "n"}:
        raise ValueError("trend must be 'c' (constant) or 'n' (no intercept)")

    if trend == "c":
        design = np.column_stack((np.ones(len(x_array)), x_array))
        coefficients, *_ = np.linalg.lstsq(design, y_array, rcond=None)
        intercept, beta = coefficients
    else:
        beta = float(np.dot(x_array, y_array) / np.dot(x_array, x_array))
        intercept = 0.0
    residuals = y_array - (intercept + beta * x_array)
    return float(intercept), float(beta), residuals


@dataclass(frozen=True)
class EngleGrangerResult:
    statistic: float
    pvalue: float
    critical_values: tuple[float, float, float]
    intercept: float
    hedge_ratio: float
    residuals: np.ndarray


def engle_granger_test(
    y: np.ndarray,
    x: np.ndarray,
    *,
    trend: str = "c",
    autolag: str | None = "aic",
) -> EngleGrangerResult:
    """Run Engle-Granger with cointegration-specific MacKinnon inference."""
    y_array = _as_finite_vector(y, "y")
    x_array = _as_finite_vector(x, "x")
    if len(y_array) != len(x_array):
        raise ValueError("x and y must have equal lengths")
    if trend not in {"c", "n"}:
        raise ValueError("trend must be 'c' or 'n'")

    statistic, pvalue, critical = coint(
        y_array, x_array, trend=trend, autolag=autolag
    )
    intercept, beta, residuals = estimate_hedge_ratio(y_array, x_array, trend=trend)
    return EngleGrangerResult(
        statistic=float(statistic),
        pvalue=float(pvalue),
        critical_values=tuple(float(value) for value in critical),
        intercept=intercept,
        hedge_ratio=beta,
        residuals=residuals,
    )


@dataclass(frozen=True)
class JohansenResult:
    trace_statistics: tuple[float, ...]
    trace_critical_values_95: tuple[float, ...]
    max_eigen_statistics: tuple[float, ...]
    max_eigen_critical_values_95: tuple[float, ...]
    trace_rank_95: int
    max_eigen_rank_95: int


def johansen_test(
    y: np.ndarray,
    x: np.ndarray,
    *,
    det_order: int = 0,
    k_ar_diff: int = 1,
) -> JohansenResult:
    """Run Johansen's system test on the bivariate series [y, x]."""
    y_array = _as_finite_vector(y, "y")
    x_array = _as_finite_vector(x, "x")
    if len(y_array) != len(x_array):
        raise ValueError("x and y must have equal lengths")
    if k_ar_diff < 1:
        raise ValueError("k_ar_diff must be at least one")

    result = coint_johansen(
        np.column_stack((y_array, x_array)),
        det_order=det_order,
        k_ar_diff=k_ar_diff,
    )
    trace_stats = np.asarray(result.lr1, dtype=float)
    trace_critical = np.asarray(result.cvt[:, 1], dtype=float)
    max_stats = np.asarray(result.lr2, dtype=float)
    max_critical = np.asarray(result.cvm[:, 1], dtype=float)
    return JohansenResult(
        trace_statistics=tuple(trace_stats.tolist()),
        trace_critical_values_95=tuple(trace_critical.tolist()),
        max_eigen_statistics=tuple(max_stats.tolist()),
        max_eigen_critical_values_95=tuple(max_critical.tolist()),
        trace_rank_95=int(np.sum(trace_stats > trace_critical)),
        max_eigen_rank_95=int(np.sum(max_stats > max_critical)),
    )
