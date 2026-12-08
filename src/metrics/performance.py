"""Return-level, risk-level, and risk-adjusted ratio metrics."""

from __future__ import annotations

import numpy as np

from metrics import _core
from metrics.base import BaseMetric, ReturnSeries

__all__ = [
    "AnnualizedReturn",
    "CalmarRatio",
    "DownsideDeviation",
    "ObservationCount",
    "OmegaRatio",
    "SharpeRatio",
    "SortinoRatio",
    "TotalReturn",
    "Volatility",
]


class ObservationCount(BaseMetric):
    """Number of usable (non-missing) return observations in the sample."""

    category = "sample"
    unit = "count"

    @property
    def name(self) -> str:
        """Summary label."""
        return "Observations"

    def calculate(self, context: ReturnSeries) -> float:
        """Return the sample size as a float for uniform summary typing."""
        return float(context.returns.size)


class TotalReturn(BaseMetric):
    """Cumulative simple return over the sample: ``prod(1 + r_t) - 1``."""

    category = "return"
    unit = "percent"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Total Return"

    def calculate(self, context: ReturnSeries) -> float:
        """Compound every observed return into a single holding-period return."""
        values = context.returns.to_numpy(dtype=float)
        return _core.growth_factor(values) - 1.0


class AnnualizedReturn(BaseMetric):
    """Compound annual growth rate (CAGR).

    Math:
        ``CAGR = (prod(1 + r_t)) ** (af / n) - 1``.
        Returns -1 for a total loss and NaN for an empty sample.
    """

    category = "return"
    unit = "percent"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Annualized Return (CAGR)"

    def calculate(self, context: ReturnSeries) -> float:
        """Annualize terminal wealth over the number of observed periods."""
        values = context.returns.to_numpy(dtype=float)
        return _core.cagr(values, context.periods_per_year)


class Volatility(BaseMetric):
    """Annualized sample standard deviation.

    Math:
        ``sigma_ann = std(r_t, ddof=1) * sqrt(af)``; NaN below two observations.
    """

    category = "risk"
    unit = "percent"
    higher_is_better = False

    @property
    def name(self) -> str:
        """Summary label."""
        return "Annualized Volatility"

    def calculate(self, context: ReturnSeries) -> float:
        """Annualize the sample standard deviation with ``ddof=1``."""
        return _core.volatility(context.returns.to_numpy(dtype=float), context.periods_per_year)


class DownsideDeviation(BaseMetric):
    """Annualized downside deviation relative to the target return.

    Math:
        ``sqrt(mean(min(r_t - target_p, 0) ** 2)) * sqrt(af)`` over *all*
        observations, which is the standard Sortino denominator.
    """

    category = "risk"
    unit = "percent"
    higher_is_better = False

    @property
    def name(self) -> str:
        """Summary label."""
        return "Downside Deviation"

    def calculate(self, context: ReturnSeries) -> float:
        """Compute the root-mean-square shortfall below the de-annualized target."""
        return _core.downside_deviation(
            context.returns.to_numpy(dtype=float),
            context.target_periodic(),
            context.periods_per_year,
        )


class SharpeRatio(BaseMetric):
    """Annualized Sharpe ratio.

    Math:
        ``(mean(r_t - rf_p) / std(r_t, ddof=1)) * sqrt(af)`` where
        ``rf_p = (1 + rf) ** (1 / af) - 1`` from the surrounding context. NaN
        when volatility is zero or the sample is empty.
    """

    category = "risk-adjusted"
    unit = "ratio"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Sharpe Ratio"

    def calculate(self, context: ReturnSeries) -> float:
        """Divide mean periodic excess return by its standard deviation."""
        values = context.returns.to_numpy(dtype=float)
        if values.size < 2:
            return float("nan")
        excess = values - context.risk_free_periodic()
        return _core.safe_ratio(excess.mean(), excess.std(ddof=1)) * np.sqrt(context.periods_per_year)


class SortinoRatio(BaseMetric):
    """Sortino ratio using the context target as the minimum acceptable return.

    Math:
        The implementation divides the mean excess over the de-annualized target
        by the *annualized* downside deviation and then multiplies by ``af``::

            (mean(r_t) - target_p) * af / downside_deviation_annualized

        Because ``downside_deviation_annualized`` already carries a
        ``sqrt(af)`` factor, this equals the conventional annualized Sortino
        ratio multiplied by ``sqrt(af)``. NaN when the downside deviation is
        zero or the sample is empty.

    Note:
        The conventional definition is
        ``(mean(r_t) - target_p) / downside_deviation_periodic * sqrt(af)``.
        The current implementation scales that value by an extra ``sqrt(af)``,
        so values are not directly comparable with other Sortino
        implementations. This docstring describes the code as written; the
        scaling is pending a decision.
    """

    category = "risk-adjusted"
    unit = "ratio"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Sortino Ratio"

    def calculate(self, context: ReturnSeries) -> float:
        """Divide mean excess over target by the annualized downside deviation, scaled by ``af``."""
        values = context.returns.to_numpy(dtype=float)
        if values.size == 0:
            return float("nan")
        target = context.target_periodic()
        deviation = _core.downside_deviation(values, target, context.periods_per_year)
        ratio = _core.safe_ratio(float(values.mean()) - target, deviation / np.sqrt(context.periods_per_year))
        return float(ratio * np.sqrt(context.periods_per_year))


class CalmarRatio(BaseMetric):
    """Annualized return divided by the absolute maximum drawdown.

    Math:
        ``CAGR / |MDD|``; NaN when the maximum drawdown is zero or the sample
        is empty.
    """

    category = "risk-adjusted"
    unit = "ratio"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Calmar Ratio"

    def calculate(self, context: ReturnSeries) -> float:
        """Ratio of compound annual growth to the deepest decline."""
        values = context.returns.to_numpy(dtype=float)
        stats = _core.drawdown_stats(values, context.returns.index)
        return _core.safe_ratio(_core.cagr(values, context.periods_per_year), abs(stats.max_drawdown))


class OmegaRatio(BaseMetric):
    """Ratio of gains to losses above an annual threshold return.

    Math:
        ``Omega = sum(max(r_t - tau_p, 0)) / sum(max(tau_p - r_t, 0))`` where
        ``tau_p`` is the geometrically de-annualized threshold; the first-order
        lower-partial-moment ratio. NaN when there are no losses.

    Args:
        threshold: Annual threshold return. ``None`` uses the context risk-free
            rate. Must be greater than -100%.
    """

    category = "risk-adjusted"
    unit = "ratio"
    higher_is_better = True

    def __init__(self, threshold: float | None = None) -> None:
        """Store and validate the annual threshold."""
        if threshold is not None and (not np.isfinite(threshold) or threshold <= -1.0):
            raise ValueError("threshold must be a finite number greater than -1.")
        self.threshold = threshold

    @property
    def name(self) -> str:
        """Summary label, including a custom threshold when supplied."""
        if self.threshold is None:
            return "Omega Ratio"
        return f"Omega Ratio ({self.threshold:.2%})"

    def calculate(self, context: ReturnSeries) -> float:
        """Accumulate first-order gains and losses around the threshold."""
        values = context.returns.to_numpy(dtype=float)
        if values.size == 0:
            return float("nan")
        annual = context.risk_free_rate if self.threshold is None else self.threshold
        excess = values - _core.periodic_rate(annual, context.periods_per_year)
        gains = float(np.clip(excess, 0.0, None).sum())
        losses = float(-np.clip(excess, None, 0.0).sum())
        return _core.safe_ratio(gains, losses)

    def __repr__(self) -> str:
        """Return the class name and configured threshold."""
        return f"{type(self).__name__}(threshold={self.threshold!r})"
