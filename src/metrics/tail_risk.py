"""Tail-risk metrics: historical and parametric VaR and expected shortfall."""

from __future__ import annotations

from typing import Literal

from metrics import _core
from metrics.base import BaseMetric, ReturnSeries

__all__ = [
    "ConditionalValueAtRisk",
    "ParametricValueAtRisk",
    "ValueAtRisk",
    "VaRMethod",
]

VaRMethod = Literal["historical", "parametric"]


def _label(confidence: float, method: str) -> str:
    """Render a confidence level as a compact percentage (``95%``).

    Args:
        confidence: Confidence level in (0, 1).
        method: Accepted for call-site symmetry; not used in the label.
    """
    return f"{confidence:.0%}"


class ValueAtRisk(BaseMetric):
    """Value at Risk as a *positive* fractional loss at a confidence level.

    Math:
        * Historical: the ``k``-th smallest return, negated, with
          ``k = max(1, ceil(n * (1 - confidence)))``.
        * Parametric: Gaussian ``VaR = -(mu + z_q * sigma)``, ``q = 1 - confidence``.

    Args:
        confidence: Confidence level in (0, 1), e.g. 0.95 or 0.99.
        method: ``"historical"`` (default) or ``"parametric"``.
    """

    category = "tail"
    unit = "percent"
    higher_is_better = False

    def __init__(self, confidence: float = 0.95, method: VaRMethod = "historical") -> None:
        """Validate and store the confidence level and estimation method."""
        _core.validate_confidence(confidence)
        _core.validate_method(method)
        self.confidence = float(confidence)
        self.method: VaRMethod = method

    @property
    def name(self) -> str:
        """Summary label including the confidence and method."""
        return f"VaR {_label(self.confidence, self.method)} ({self.method})"

    def calculate(self, context: ReturnSeries) -> float:
        """Return the loss threshold as a positive fraction."""
        values = context.returns.to_numpy(dtype=float)
        if self.method == "historical":
            return _core.historical_var(values, self.confidence)
        return _core.parametric_var(values, self.confidence)

    def __repr__(self) -> str:
        """Return the class name with its configuration."""
        return f"{type(self).__name__}(confidence={self.confidence!r}, method={self.method!r})"


class ConditionalValueAtRisk(BaseMetric):
    """Expected shortfall: the mean loss beyond the VaR threshold.

    Math:
        * Historical: mean of the ``k`` worst returns, negated.
        * Parametric: ``ES = -mu + sigma * phi(z_q) / q`` for a Gaussian.

    Args:
        confidence: Confidence level in (0, 1), e.g. 0.95 or 0.99.
        method: ``"historical"`` (default) or ``"parametric"``.
    """

    category = "tail"
    unit = "percent"
    higher_is_better = False

    def __init__(self, confidence: float = 0.95, method: VaRMethod = "historical") -> None:
        """Validate and store the confidence level and estimation method."""
        _core.validate_confidence(confidence)
        _core.validate_method(method)
        self.confidence = float(confidence)
        self.method: VaRMethod = method

    @property
    def name(self) -> str:
        """Summary label including the confidence and method."""
        return f"CVaR {_label(self.confidence, self.method)} ({self.method})"

    def calculate(self, context: ReturnSeries) -> float:
        """Return the expected loss as a positive fraction."""
        values = context.returns.to_numpy(dtype=float)
        if self.method == "historical":
            return _core.historical_cvar(values, self.confidence)
        return _core.parametric_cvar(values, self.confidence)

    def __repr__(self) -> str:
        """Return the class name with its configuration."""
        return f"{type(self).__name__}(confidence={self.confidence!r}, method={self.method!r})"


class ParametricValueAtRisk(ValueAtRisk):
    """Gaussian Value at Risk; a convenience wrapper fixing ``method="parametric"``.

    Useful for building default metric lists without repeating the method flag.
    There is no equivalent wrapper for :class:`ConditionalValueAtRisk`; pass
    ``method="parametric"`` to that class directly.
    """

    def __init__(self, confidence: float = 0.95) -> None:
        """Fix the estimation method to the normal approximation."""
        super().__init__(confidence=confidence, method="parametric")
