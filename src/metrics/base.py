"""Define the metric plugin interface and the shared return-series context.

Two objects make the plugin architecture work:

* :class:`ReturnSeries` — an immutable, validated snapshot of the inputs (clean
  simple returns, optional benchmark, and the annualized conventions). Every
  metric receives exactly this object, so a metric never re-parses or re-cleans
  the data and cannot depend on construction order.
* :class:`BaseMetric` — the abstract contract every metric implements. It
  enforces a ``name`` property and a ``calculate(context)`` method, and exposes
  optional reporting metadata (``category``, ``higher_is_better``) so the
  aggregator can render results without knowing concrete metric types.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from metrics import _core

__all__ = ["BaseMetric", "MetricKind", "ReturnSeries"]

ReturnType = Literal["simple", "log"]
MetricKind = Literal["scalar", "series", "stats"]


@dataclass(frozen=True)
class ReturnSeries:
    """Immutable, validated context handed to every metric.

    All returns are **simple** returns with missing and infinite observations
    removed. When both sides are pandas objects the benchmark is aligned to the
    return index; when `returns` is an array the benchmark is aligned
    positionally. Build instances with :meth:`from_inputs`; the constructor is
    left to dataclass semantics.

    Attributes:
        returns: Clean simple returns, named ``returns``.
        benchmark: Benchmark simple returns aligned to `returns`, or None.
        periods_per_year: Annualization factor ``af`` (252 for daily data).
        risk_free_rate: Annual risk-free rate; use :meth:`risk_free_periodic`.
        target_return: Annual minimum-acceptable return for downside metrics.
    """

    returns: pd.Series
    benchmark: pd.Series | None
    periods_per_year: float
    risk_free_rate: float
    target_return: float

    @classmethod
    def from_inputs(
        cls,
        returns: pd.Series | np.ndarray,
        *,
        return_type: ReturnType = "simple",
        benchmark: pd.Series | np.ndarray | None = None,
        risk_free_rate: float = 0.0,
        periods_per_year: float = 252.0,
        target_return: float = 0.0,
    ) -> ReturnSeries:
        """Validate raw inputs and build the cleaned context.

        Args:
            returns: Periodic portfolio returns (Series keeps its index; an
                array gets a positional ``RangeIndex``). Missing and infinite
                values are dropped. Simple returns must be at or above -100%.
            return_type: ``"simple"`` or ``"log"``; log returns are converted
                with ``expm1`` so all metrics share one compounding basis.
            benchmark: Optional benchmark returns. A Series is joined to the
                returns on its index, so a Series whose index does not overlap
                the return index yields an empty sample; an array is aligned
                positionally and must match the return length.
            risk_free_rate: Annual risk-free rate, greater than -100%.
            periods_per_year: Annualization factor, positive.
            target_return: Annual minimum-acceptable return, greater than -100%.

        Returns:
            A validated :class:`ReturnSeries`.

        Raises:
            TypeError: If `returns` or `benchmark` is not a Series or array.
            ValueError: If a parameter is out of range, an array is not 1-D,
                positional lengths differ, or a return is below -100%. A Series
                benchmark whose length differs from a Series of returns raises
                pandas' own length-mismatch error before this check.

        Example:
            >>> context = ReturnSeries.from_inputs(np.array([0.01, 0.02]))
        """
        if return_type not in ("simple", "log"):
            raise ValueError(f"return_type must be 'simple' or 'log', got {return_type!r}.")
        if not np.isfinite(periods_per_year) or periods_per_year <= 0:
            raise ValueError("periods_per_year must be a positive finite number.")
        if not np.isfinite(risk_free_rate) or risk_free_rate <= -1.0:
            raise ValueError("risk_free_rate must be a finite number greater than -1.")
        if not np.isfinite(target_return) or target_return <= -1.0:
            raise ValueError("target_return must be a finite number greater than -1.")

        raw = _core.as_series(returns, name="returns")
        raw_benchmark = (
            None
            if benchmark is None
            else _core.as_series(
                benchmark,
                name="benchmark",
                index=raw.index if isinstance(returns, pd.Series) else None,
            )
        )

        simple = np.expm1(raw) if return_type == "log" else raw.astype(float)
        benchmark_simple = (
            None
            if raw_benchmark is None
            else (np.expm1(raw_benchmark) if return_type == "log" else raw_benchmark.astype(float))
        )

        if benchmark_simple is None:
            pair = pd.DataFrame({"returns": simple})
        elif isinstance(returns, pd.Series):
            pair = pd.concat(
                [simple.rename("returns"), benchmark_simple.rename("benchmark")], axis=1, join="inner"
            )
        else:
            if len(benchmark_simple) != len(simple):
                raise ValueError(
                    f"benchmark has {len(benchmark_simple)} observations but returns has {len(simple)}."
                )
            pair = pd.concat([simple.rename("returns"), benchmark_simple.rename("benchmark")], axis=1)

        pair = _core.clean_frame(pair)
        clean_returns = pair["returns"]
        clean_benchmark = pair["benchmark"] if benchmark_simple is not None else None

        for label, series in (("Simple returns", clean_returns), ("Benchmark returns", clean_benchmark)):
            if series is not None and (series < -1.0).any():
                raise ValueError(f"{label} must be greater than -100%; found {series.index[series < -1.0][0]!r}.")

        return cls(
            returns=clean_returns.astype(float),
            benchmark=None if clean_benchmark is None else clean_benchmark.astype(float),
            periods_per_year=float(periods_per_year),
            risk_free_rate=float(risk_free_rate),
            target_return=float(target_return),
        )

    def risk_free_periodic(self) -> float:
        """Geometrically de-annualized risk-free rate per period."""
        return _core.periodic_rate(self.risk_free_rate, self.periods_per_year)

    def target_periodic(self) -> float:
        """Geometrically de-annualized minimum-acceptable return per period."""
        return _core.periodic_rate(self.target_return, self.periods_per_year)

    def to_frame(self) -> pd.DataFrame:
        """Return the portfolio (and benchmark) as a two-column frame."""
        columns = {"returns": self.returns}
        if self.benchmark is not None:
            columns["benchmark"] = self.benchmark
        return pd.DataFrame(columns)

    def with_benchmark_span(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return aligned ``(portfolio, benchmark)`` arrays, or None if unavailable."""
        if self.benchmark is None:
            return None
        frame = self.to_frame().dropna()
        if frame.empty:
            return None
        return (
            frame["returns"].to_numpy(dtype=float),
            frame["benchmark"].to_numpy(dtype=float),
        )


class BaseMetric(ABC):
    """Abstract contract for a single portfolio metric.

    Subclasses implement :meth:`calculate` and :attr:`name`; they may override
    :attr:`category`, :attr:`unit`, and :attr:`higher_is_better` to control
    reporting. Instances are stateless with respect to data: the same object can
    be reused across many :class:`~metrics.portfolio_metrics.PortfolioMetrics`
    instances.

    Attributes:
        category: Reporting group (``sample``, ``return``, ``risk``, ...).
        unit: Unit used for display formatting.
        higher_is_better: Optional direction hint for ranking metrics.

    Example:
        >>> class HasOne(BaseMetric):
        ...     name = "has_one"
        ...     def calculate(self, context):
        ...         return 1.0
        >>> HasOne().calculate(None)
        1.0
    """

    kind: MetricKind = "scalar"
    category: str = "general"
    unit: str = "ratio"
    higher_is_better: bool | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable, summary-unique metric label."""

    @abstractmethod
    def calculate(self, context: ReturnSeries) -> float | pd.Series | dict[str, float]:
        """Evaluate the metric for one return-series context.

        Args:
            context: Cleaned returns, optional aligned benchmark, and the
                annualization conventions to apply.

        Returns:
            A scalar for scalar metrics, a labelled Series for time-varying
            metrics (``kind="series"``), or a label-to-value mapping for
            multi-output metrics (``kind="stats"``).
        """

    def requires_benchmark(self) -> bool:
        """Whether the metric needs a benchmark series to produce a value.

        Advisory only: :class:`~metrics.portfolio_metrics.PortfolioMetrics`
        does not enforce it, so a benchmark-dependent metric registered without
        a benchmark simply reports NaN.
        """
        return False

    def output_names(self) -> list[str]:
        """Names of the summary rows this metric contributes.

        Scalar and series metrics contribute one row under :attr:`name`;
        multi-output metrics override this to list their keys.
        """
        return [self.name]

    def validate(self) -> None:
        """Reject invalid configuration at construction time.

        The default implementation accepts every configuration; parameterized
        metrics override it so errors surface where the metric is created.
        """

    def __repr__(self) -> str:
        """Return the concrete class name."""
        return f"{type(self).__name__}()"
