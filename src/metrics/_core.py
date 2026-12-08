"""Pure numeric kernels shared by the metric classes.

Every formula lives here exactly once; concrete metric classes and the
backwards-compatible :class:`~metrics.portfolio_metrics.PortfolioMetrics`
properties both call these functions, guaranteeing identical numbers.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
import pandas as pd

VaRMethod = Literal["historical", "parametric"]
"""Supported tail-risk estimation methods.

Note:
    :mod:`metrics.tail_risk` defines its own ``VaRMethod`` alias; this one is
    currently unused and kept for reference.
"""

_NORMAL = NormalDist()


@dataclass(frozen=True)
class DrawdownStats:
    """Describe the deepest peak-to-trough decline and its recovery.

    Attributes:
        max_drawdown: Deepest peak-to-trough decline, non-positive (e.g. ``-0.25``).
        peak_date: Index label of the preceding high-water mark, or None when the
            high-water mark is the inception value (before the first observation).
        trough_date: Index label of the drawdown trough, or None without a drawdown.
        recovery_date: Index label where wealth regains the pre-drawdown peak, or
            None if it never does.
        decline_periods: Number of periods from peak to trough.
        recovery_periods: Number of periods from trough to recovery; NaN if the
            drawdown is not recovered by the end of the sample.
        underwater_periods: Total periods from peak to recovery; NaN if unrecovered.
    """

    max_drawdown: float
    peak_date: Hashable | None
    trough_date: Hashable | None
    recovery_date: Hashable | None
    decline_periods: int
    recovery_periods: float
    underwater_periods: float


# --------------------------------------------------------------------------- #
# Input coercion
# --------------------------------------------------------------------------- #


def as_series(
    values: pd.Series | np.ndarray,
    *,
    name: str,
    index: pd.Index | None = None,
) -> pd.Series:
    """Coerce a 1-D Series or array to a float Series without mutating the input."""
    if isinstance(values, pd.Series):
        return values.astype(float)
    if isinstance(values, np.ndarray):
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}.")
        if not np.issubdtype(array.dtype, np.number):
            raise TypeError(f"{name} must contain numeric values, got dtype {array.dtype}.")
        return pd.Series(array.astype(float), index=index, name=name)
    raise TypeError(f"{name} must be a pandas Series or numpy array, got {type(values).__name__}")


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with NaN or infinite values so all columns stay row-aligned."""
    finite = np.isfinite(frame.to_numpy(dtype=float))
    return frame.loc[finite.all(axis=1)]


# --------------------------------------------------------------------------- #
# Scalar helpers
# --------------------------------------------------------------------------- #


def safe_ratio(numerator: float, denominator: float) -> float:
    """Divide, returning NaN when the denominator is zero or either side is non-finite."""
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0.0:
        return float("nan")
    return float(numerator / denominator)


def periodic_rate(annual: float, periods_per_year: float) -> float:
    """Geometrically de-annualize a rate: ``(1 + annual) ** (1 / af) - 1``."""
    return float((1.0 + annual) ** (1.0 / periods_per_year) - 1.0)


# --------------------------------------------------------------------------- #
# Return and risk level
# --------------------------------------------------------------------------- #


def growth_factor(values: np.ndarray) -> float:
    """Terminal wealth from a starting value of 1.0: ``prod(1 + r_t)``."""
    return float(np.prod(1.0 + values))


def cagr(values: np.ndarray, periods_per_year: float) -> float:
    """Compound annual growth rate; -1 for a total loss, NaN for an empty sample."""
    if values.size == 0:
        return float("nan")
    growth = growth_factor(values)
    if growth <= 0.0:
        return -1.0
    return float(growth ** (periods_per_year / values.size) - 1.0)


def volatility(values: np.ndarray, periods_per_year: float) -> float:
    """Annualized sample standard deviation (``ddof=1``); NaN below two observations."""
    if values.size < 2:
        return float("nan")
    return float(values.std(ddof=1) * np.sqrt(periods_per_year))


def downside_deviation(values: np.ndarray, target_periodic: float, periods_per_year: float) -> float:
    """Annualized root-mean-square shortfall below the target, over all observations."""
    if values.size == 0:
        return float("nan")
    shortfall = np.minimum(values - target_periodic, 0.0)
    return float(np.sqrt(np.mean(shortfall**2)) * np.sqrt(periods_per_year))


def skewness(values: np.ndarray) -> float:
    """Bias-corrected Fisher-Pearson skewness; NaN below three observations."""
    if values.size < 3:
        return float("nan")
    return float(pd.Series(values).skew())


def excess_kurtosis(values: np.ndarray) -> float:
    """Fisher excess kurtosis (normal = 0); NaN below four observations."""
    if values.size < 4:
        return float("nan")
    return float(pd.Series(values).kurt())


# --------------------------------------------------------------------------- #
# Drawdown
# --------------------------------------------------------------------------- #


def equity_curve(values: np.ndarray) -> np.ndarray:
    """Growth of 1.0: the cumulative product of gross returns."""
    return np.cumprod(1.0 + values)


def drawdown_path(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(wealth, running_peak, drawdown)`` including the inception value at 0."""
    wealth = np.concatenate(([1.0], equity_curve(values)))
    peaks = np.maximum.accumulate(wealth)
    drawdown = np.divide(wealth, peaks, out=np.zeros_like(wealth), where=peaks > 0.0) - 1.0
    return wealth, peaks, drawdown


def drawdown_stats(values: np.ndarray, index: pd.Index) -> DrawdownStats:
    """Locate the deepest drawdown and measure its decline, recovery, and underwater spans.

    Args:
        values: Simple returns as a 1-D array.
        index: Observation labels aligned with `values`; used to date the events.

    Returns:
        The maximum drawdown together with its datings and period counts.
    """
    if values.size == 0:
        return DrawdownStats(float("nan"), None, None, None, 0, float("nan"), float("nan"))

    wealth, peaks, drawdown = drawdown_path(values)
    trough = int(np.argmin(drawdown))
    if trough == 0:
        return DrawdownStats(0.0, None, None, None, 0, 0.0, 0.0)

    peak_value = float(peaks[trough])
    peak = int(np.flatnonzero(wealth[: trough + 1] >= peak_value)[-1])
    recovered = np.flatnonzero(wealth[trough + 1 :] >= peak_value)
    recovery = trough + 1 + int(recovered[0]) if recovered.size else None

    def label(position: int | None) -> Hashable | None:
        """Map a wealth position (0 = inception) to a return index label."""
        if position is None or position == 0:
            return None
        return index[position - 1]

    return DrawdownStats(
        max_drawdown=float(drawdown[trough]),
        peak_date=label(peak),
        trough_date=label(trough),
        recovery_date=label(recovery),
        decline_periods=trough - peak,
        recovery_periods=float(recovery - trough) if recovery is not None else float("nan"),
        underwater_periods=float(recovery - peak) if recovery is not None else float("nan"),
    )


# --------------------------------------------------------------------------- #
# Tail risk
# --------------------------------------------------------------------------- #


def validate_confidence(confidence: float) -> None:
    """Ensure the confidence level is a probability strictly inside (0, 1)."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}.")


def validate_method(method: str) -> None:
    """Ensure the tail-risk estimation method is supported."""
    if method not in ("historical", "parametric"):
        raise ValueError(f"method must be 'historical' or 'parametric', got {method!r}.")


def normal_quantile(confidence: float) -> float:
    """Return ``Phi^-1(1 - confidence)``, the lower-tail z-score."""
    return float(_NORMAL.inv_cdf(1.0 - confidence))


def empirical_tail(values: np.ndarray, confidence: float) -> tuple[float, float]:
    """Return the ``k``-th smallest return and the mean of the ``k`` worst returns.

    ``k = max(1, ceil(n * (1 - confidence)))``. The epsilon absorbs binary
    floating-point representation error so exact-integer tail sizes (e.g.
    ``n = 1000`` at 95%) are not rounded up by one observation.
    """
    ordered = np.sort(values)
    alpha = 1.0 - confidence
    tail_size = min(ordered.size, max(1, int(np.ceil(ordered.size * alpha - 1e-9))))
    tail = ordered[:tail_size]
    return float(tail[-1]), float(tail.mean())


def historical_var(values: np.ndarray, confidence: float) -> float:
    """Historical VaR: the negation of the ``k``-th smallest return."""
    if values.size == 0:
        return float("nan")
    return float(-empirical_tail(values, confidence)[0])


def historical_cvar(values: np.ndarray, confidence: float) -> float:
    """Historical CVaR: the negation of the mean of the ``k`` worst returns."""
    if values.size == 0:
        return float("nan")
    return float(-empirical_tail(values, confidence)[1])


def parametric_var(values: np.ndarray, confidence: float) -> float:
    """Gaussian VaR: ``-(mu + z_q * sigma)`` with ``q = 1 - confidence``."""
    if values.size < 2:
        return float("nan")
    z = normal_quantile(confidence)
    return float(-(values.mean() + z * values.std(ddof=1)))


def parametric_cvar(values: np.ndarray, confidence: float) -> float:
    """Gaussian expected shortfall: ``-mu + sigma * phi(z_q) / q``."""
    if values.size < 2:
        return float("nan")
    q = 1.0 - confidence
    z = normal_quantile(confidence)
    density = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return float(-values.mean() + values.std(ddof=1) * density / q)


# --------------------------------------------------------------------------- #
# Benchmark-relative
# --------------------------------------------------------------------------- #


def beta(values: np.ndarray, benchmark: np.ndarray) -> float:
    """OLS slope ``cov(r, b) / var(b)`` with ``ddof=1``."""
    if values.size < 2 or values.size != benchmark.size:
        return float("nan")
    return safe_ratio(
        float(np.cov(values, benchmark, ddof=1)[0, 1]),
        float(np.var(benchmark, ddof=1)),
    )


def alpha(
    values: np.ndarray,
    benchmark: np.ndarray,
    risk_free_periodic: float,
    periods_per_year: float,
) -> float:
    """Annualized Jensen's alpha using the OLS beta."""
    slope = beta(values, benchmark)
    if not np.isfinite(slope):
        return float("nan")
    portfolio_excess = float(values.mean()) - risk_free_periodic
    benchmark_excess = float(benchmark.mean()) - risk_free_periodic
    return float((portfolio_excess - slope * benchmark_excess) * periods_per_year)


def tracking_error(values: np.ndarray, benchmark: np.ndarray, periods_per_year: float) -> float:
    """Annualized standard deviation of active returns ``r_t - b_t``."""
    if values.size < 2 or values.size != benchmark.size:
        return float("nan")
    return float((values - benchmark).std(ddof=1) * np.sqrt(periods_per_year))


def information_ratio(values: np.ndarray, benchmark: np.ndarray, periods_per_year: float) -> float:
    """Annualized mean active return divided by its standard deviation."""
    if values.size < 2 or values.size != benchmark.size:
        return float("nan")
    active = values - benchmark
    return float(safe_ratio(active.mean(), active.std(ddof=1)) * np.sqrt(periods_per_year))
