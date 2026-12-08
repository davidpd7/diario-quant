"""Standalone log-return helper.

This module is independent of the plugin architecture in
:mod:`metrics.base` and :mod:`metrics.portfolio_metrics`: :class:`LogReturn`
is a plain helper, not a :class:`~metrics.base.BaseMetric`, so it cannot be
registered with :class:`~metrics.portfolio_metrics.PortfolioMetrics`.

Note:
    The module is named ``metrics.metrics``, which shadows the ``metrics``
    package for ``import metrics``. Import it as ``from metrics.metrics import
    LogReturn``; running a sibling module as a script (for example
    ``python src/metrics/benchmark.py``) fails because ``from metrics import
    _core`` then resolves to this module.
"""

from typing import Any, Protocol, overload
import numpy as np
import pandas as pd


class Metric(Protocol):
    """Structural protocol for a named calculation over input data.

    This is a typing-only contract: it is not ``@runtime_checkable``, so
    ``isinstance(obj, Metric)`` raises ``TypeError``. Concrete implementations
    are expected to expose a ``name`` attribute and a ``compute`` method.

    Attributes:
        name: Identifier for the metric.

    Example:
        >>> metric = LogReturn()
    """
    def __init__(self, name: str) -> None:
        self.name = name
    def compute(self, data: Any) -> Any:
        """Compute the metric; concrete implementations define accepted inputs and results."""
        ...


class LogReturn(Metric):
    """Compute natural-log price changes along the observation axis.

    This is a standalone helper, not a :class:`~metrics.base.BaseMetric`; use
    :class:`~metrics.base.ReturnSeries` with ``return_type="log"`` to feed log
    returns into the metric plugins.

    Attributes:
        name: Identifier for this metric instance.

    Example:
        >>> LogReturn().compute(np.array([1.0, 2.0]))
        array([0.69314718])
    """
    def __init__(self, name: str = "log_return") -> None:
        """Store the metric identifier.

        Args:
            name: Custom identifier for this metric. Defaults to "log_return".
        """
        super().__init__(name)

    def __repr__(self) -> str:
        """Return the class name and configured metric identifier."""
        return f"{type(self).__name__}(name={self.name!r})"

    def compute(
            self, 
            data: pd.Series | pd.DataFrame | np.ndarray
        ) -> pd.Series | pd.DataFrame | np.ndarray:
        """Compute the log return of the input data.

        Parameters
        ----------
        data : pd.Series | pd.DataFrame | np.ndarray
            The input data for which to compute log returns.

        Returns
        -------
        pd.Series | pd.DataFrame | np.ndarray
            Natural-log changes along axis 0. Arrays lose the first row; pandas objects keep
            their index and shape with a missing first row. Missing prices propagate to
            adjacent returns. Zero or negative inputs follow NumPy's logarithm semantics
            (infinities or NaNs, potentially with runtime warnings); no validation is applied.
        """
        if isinstance(data, np.ndarray):
            return np.diff(np.log(data), axis=0)
        return np.log(data / data.shift(1))
