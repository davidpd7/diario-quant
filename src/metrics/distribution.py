"""Distribution-shape metrics."""

from __future__ import annotations

from metrics import _core
from metrics.base import BaseMetric, ReturnSeries

__all__ = ["ExcessKurtosis", "Skewness"]


class Skewness(BaseMetric):
    """Sample skewness (bias-corrected Fisher-Pearson).

    Math:
        ``g1 * sqrt(n(n-1)) / (n-2)`` as computed by ``pandas.Series.skew``.
        NaN below three observations.
    """

    category = "distribution"
    unit = "ratio"

    @property
    def name(self) -> str:
        """Summary label."""
        return "Skewness"

    def calculate(self, context: ReturnSeries) -> float:
        """Compute the third standardized moment of the sample."""
        return _core.skewness(context.returns.to_numpy(dtype=float))


class ExcessKurtosis(BaseMetric):
    """Sample excess kurtosis (Fisher; normal = 0).

    Math:
        Bias-corrected fourth standardized moment minus 3, as computed by
        ``pandas.Series.kurt``. NaN below four observations.
    """

    category = "distribution"
    unit = "ratio"

    @property
    def name(self) -> str:
        """Summary label."""
        return "Excess Kurtosis"

    def calculate(self, context: ReturnSeries) -> float:
        """Compute the fourth standardized moment minus three."""
        return _core.excess_kurtosis(context.returns.to_numpy(dtype=float))
