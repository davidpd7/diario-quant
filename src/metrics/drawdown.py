"""Drawdown level and duration metrics."""

from __future__ import annotations

import pandas as pd

from metrics import _core
from metrics.base import BaseMetric, ReturnSeries

__all__ = ["DrawdownDuration", "DrawdownSeries", "MaxDrawdown"]


class MaxDrawdown(BaseMetric):
    """Deepest peak-to-trough decline, reported non-positive.

    Math:
        ``MDD = min_t(eq_t / max_{s<=t}(eq_s) - 1)`` where ``eq`` is the growth
        of 1.0. A path that never declines reports 0.0.
    """

    category = "drawdown"
    unit = "percent"
    higher_is_better = True

    @property
    def name(self) -> str:
        """Summary label."""
        return "Max Drawdown"

    def calculate(self, context: ReturnSeries) -> float:
        """Return the minimum drawdown of the wealth path."""
        stats = _core.drawdown_stats(context.returns.to_numpy(dtype=float), context.returns.index)
        return stats.max_drawdown


class DrawdownDuration(BaseMetric):
    """Maximum-drawdown decline, recovery, and total underwater durations.

    Durations are counted in observation periods; divide by
    ``periods_per_year`` to express them in years. An unrecovered drawdown
    reports NaN for its recovery and underwater durations.
    """

    kind = "stats"
    category = "drawdown"
    unit = "periods"

    _OUTPUTS = (
        "Max Drawdown Decline (periods)",
        "Max Drawdown Recovery (periods)",
        "Max Drawdown Underwater (periods)",
    )

    @property
    def name(self) -> str:
        """Reporting prefix; individual outputs extend it."""
        return "Max Drawdown Duration"

    def output_names(self) -> list[str]:
        """Return the three duration row labels."""
        return list(self._OUTPUTS)

    def calculate(self, context: ReturnSeries) -> dict[str, float]:
        """Return the three duration outputs keyed by their summary labels."""
        stats = _core.drawdown_stats(context.returns.to_numpy(dtype=float), context.returns.index)
        return {
            self._OUTPUTS[0]: float(stats.decline_periods),
            self._OUTPUTS[1]: stats.recovery_periods,
            self._OUTPUTS[2]: stats.underwater_periods,
        }


class DrawdownSeries(BaseMetric):
    """Full drawdown path: fractional decline from the running high-water mark."""

    kind = "series"
    category = "drawdown"
    unit = "percent"

    @property
    def name(self) -> str:
        """Summary label."""
        return "Drawdown Series"

    def calculate(self, context: ReturnSeries) -> pd.Series:
        """Return the drawdown at each observation, indexed like the returns."""
        _, _, drawdown = _core.drawdown_path(context.returns.to_numpy(dtype=float))
        return pd.Series(drawdown[1:], index=context.returns.index, name="drawdown")
