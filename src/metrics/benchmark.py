"""Benchmark-relative metrics. Each returns NaN when no benchmark is available."""

from __future__ import annotations

from metrics import _core
from metrics.base import BaseMetric, ReturnSeries

__all__ = ["Alpha", "Beta", "InformationRatio", "TrackingError"]


class Beta(BaseMetric):
    """Market sensitivity: the OLS slope of portfolio on benchmark returns.

    Math:
        ``beta = cov(r, b) / var(b)`` with ``ddof=1``. NaN without a benchmark,
        below two aligned observations, or when benchmark variance is zero.
    """

    category = "benchmark"
    unit = "ratio"

    @property
    def name(self) -> str:
        """Summary label."""
        return "Beta"

    def requires_benchmark(self) -> bool:
        """Beta needs a benchmark series."""
        return True

    def calculate(self, context: ReturnSeries) -> float:
        """Regress portfolio returns on the benchmark."""
        pair = context.with_benchmark_span()
        return float("nan") if pair is None else _core.beta(*pair)


class Alpha(BaseMetric):
    """Annualized Jensen's alpha.

    Math:
        ``alpha = af * ((mean(r) - rf_p) - beta * (mean(b) - rf_p))``, an
        arithmetic annualization of the per-period excess return.
    """

    category = "benchmark"
    unit = "percent"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Alpha (annualized)"

    def requires_benchmark(self) -> bool:
        """Alpha needs a benchmark series."""
        return True

    def calculate(self, context: ReturnSeries) -> float:
        """Annualize the CAPM residual mean."""
        pair = context.with_benchmark_span()
        if pair is None:
            return float("nan")
        return _core.alpha(*pair, context.risk_free_periodic(), context.periods_per_year)


class TrackingError(BaseMetric):
    """Annualized standard deviation of active returns ``r_t - b_t``."""

    category = "benchmark"
    unit = "percent"
    higher_is_better = False

    @property
    def name(self) -> str:
        """Summary label."""
        return "Tracking Error"

    def requires_benchmark(self) -> bool:
        """Tracking error needs a benchmark series."""
        return True

    def calculate(self, context: ReturnSeries) -> float:
        """Measure dispersion of active returns."""
        pair = context.with_benchmark_span()
        return float("nan") if pair is None else _core.tracking_error(*pair, context.periods_per_year)


class InformationRatio(BaseMetric):
    """Annualized active return divided by tracking error.

    Math:
        ``mean(r_t - b_t) / std(r_t - b_t, ddof=1) * sqrt(af)``. NaN when the
        benchmark is absent or active returns have no dispersion.
    """

    category = "benchmark"
    unit = "ratio"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Information Ratio"

    def requires_benchmark(self) -> bool:
        """Information ratio needs a benchmark series."""
        return True

    def calculate(self, context: ReturnSeries) -> float:
        """Divide mean active return by active volatility."""
        pair = context.with_benchmark_span()
        return float("nan") if pair is None else _core.information_ratio(*pair, context.periods_per_year)
