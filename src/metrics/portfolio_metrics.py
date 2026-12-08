"""Portfolio performance and risk analytics from a series of periodic returns.

The module exposes :class:`PortfolioMetrics`, an aggregator that evaluates a
sequence of independent :class:`~metrics.base.BaseMetric` plugins against one
return series (and an optional benchmark) and reports them as a tidy table.

Architecture
------------
* Every metric is its own :class:`~metrics.base.BaseMetric` subclass with a
  ``name`` property and a ``calculate(context)`` method, e.g.
  :class:`~metrics.performance.SharpeRatio`,
  :class:`~metrics.drawdown.MaxDrawdown`,
  :class:`~metrics.tail_risk.ValueAtRisk`.
* :class:`~metrics.base.ReturnSeries` is the validated, cleaned data context
  every metric receives, so metrics stay stateless and composable.
* :class:`PortfolioMetrics` injects metrics via its constructor, runs them in
  order, and can accept more with :meth:`PortfolioMetrics.add_metric`.

Conventions
-----------
* **Return type.** ``return_type="simple"`` (default) expects periodic simple
  returns ``r_t``; ``"log"`` expects log returns ``log(1 + r_t)``. They are
  converted to simple returns via ``expm1`` so every metric shares one
  compounding basis.
* **Sign convention.** Drawdowns and VaR/CVaR are reported as *positive* losses,
  except max drawdown, which is non-positive.
* **Annualization.** ``periods_per_year`` (``af``) sets the frequency. The
  annual risk-free rate is de-annualized geometrically:
  ``rf_p = (1 + rf) ** (1 / af) - 1``.
* **Missing data.** ``NaN``/``inf`` observations are dropped before any
  computation; the effective sample is the ``Observations`` metric.
* **Undefined values.** Ratios with a zero or non-finite denominator return
  ``NaN`` rather than ``inf`` so summaries remain numerically safe.
* **Known deviation.** :class:`~metrics.performance.SortinoRatio` scales the
  conventional annualized ratio by an extra ``sqrt(af)``; see its docstring.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from metrics import _core
from metrics.base import BaseMetric, ReturnSeries, ReturnType
from metrics.benchmark import Alpha, Beta, InformationRatio, TrackingError
from metrics.distribution import ExcessKurtosis, Skewness
from metrics.drawdown import DrawdownDuration, MaxDrawdown
from metrics.performance import (
    AnnualizedReturn,
    CalmarRatio,
    DownsideDeviation,
    ObservationCount,
    OmegaRatio,
    SharpeRatio,
    SortinoRatio,
    TotalReturn,
    Volatility,
)
from metrics.tail_risk import ConditionalValueAtRisk, ValueAtRisk

__all__ = [
    "DEFAULT_METRICS",
    "DrawdownStats",
    "PortfolioMetrics",
    "benchmark_metrics",
    "standard_metrics",
]

DrawdownStats = _core.DrawdownStats
"""Re-export of :class:`metrics._core.DrawdownStats` for callers of this module."""


def standard_metrics() -> list[BaseMetric]:
    """Build a fresh list of the standard metric set.

    Returns:
        One instance each of the sample, return, risk, ratio, drawdown,
        distribution, and tail metrics. Benchmark metrics are omitted because
        they require a benchmark series.
    """
    return [
        ObservationCount(),
        TotalReturn(),
        AnnualizedReturn(),
        Volatility(),
        DownsideDeviation(),
        SharpeRatio(),
        SortinoRatio(),
        CalmarRatio(),
        OmegaRatio(),
        MaxDrawdown(),
        DrawdownDuration(),
        Skewness(),
        ExcessKurtosis(),
        ValueAtRisk(0.95),
        ConditionalValueAtRisk(0.95),
        ValueAtRisk(0.99),
        ConditionalValueAtRisk(0.99),
        ValueAtRisk(0.95, "parametric"),
        ConditionalValueAtRisk(0.95, "parametric"),
        ValueAtRisk(0.99, "parametric"),
        ConditionalValueAtRisk(0.99, "parametric"),
    ]


def benchmark_metrics() -> list[BaseMetric]:
    """Build a fresh list of the benchmark-relative metrics.

    Returns:
        Beta, annualized alpha, tracking error, and information ratio.
    """
    return [Beta(), Alpha(), TrackingError(), InformationRatio()]


DEFAULT_METRICS: tuple[BaseMetric, ...] = tuple(standard_metrics())


class PortfolioMetrics:
    """Evaluate injected metric plugins over one return series.

    Metrics are the unit of extension: pass instances to the constructor or add
    them later with :meth:`add_metric`. The aggregator owns no formulas; it
    builds one :class:`~metrics.base.ReturnSeries` context and dispatches it to
    every metric in registration order.

    Attributes:
        risk_free_rate: Annual risk-free rate, shared with every metric.
        periods_per_year: Periods per year used to annualize (252 for daily).
        target_return: Annual minimum-acceptable return for downside metrics.
        metrics: Read-only tuple of the metrics currently registered.

    Example:
        >>> returns = pd.Series([0.10, -0.05, 0.02, 0.03])
        >>> engine = PortfolioMetrics(
        ...     returns,
        ...     metrics=[AnnualizedReturn(), SharpeRatio(), MaxDrawdown()],
        ...     periods_per_year=4,
        ... )
        >>> sorted(engine.compute())
        ['Annualized Return (CAGR)', 'Max Drawdown', 'Sharpe Ratio']
        >>> engine.add_metric(TotalReturn()).compute()["Total Return"] > 0
        True
    """

    def __init__(
        self,
        returns: pd.Series | np.ndarray,
        *,
        metrics: Iterable[BaseMetric] | None = None,
        return_type: ReturnType = "simple",
        benchmark: pd.Series | np.ndarray | None = None,
        risk_free_rate: float = 0.0,
        periods_per_year: float = 252.0,
        target_return: float = 0.0,
        include_benchmark_metrics: bool = True,
    ) -> None:
        """Validate inputs, build the data context, and register metrics.

        Args:
            returns: Periodic portfolio returns. A Series keeps its index; an
                array gets a positional ``RangeIndex``. Missing and infinite
                values are dropped. Simple returns must be at or above -100%.
            metrics: Metric instances to evaluate. Defaults to
                :func:`standard_metrics`, plus :func:`benchmark_metrics` when a
                benchmark is supplied. Instances are stored, not copied.
            return_type: ``"simple"`` for simple returns or ``"log"`` for log
                returns, which are converted with ``expm1``.
            benchmark: Optional benchmark returns. A Series is joined to the
                returns on its index, so a Series whose index does not overlap
                the return index yields an empty sample; an array is aligned
                positionally and must match the return length.
            risk_free_rate: Annual risk-free rate. Must be greater than -100%.
            periods_per_year: Annualization factor ``af``. Must be positive.
            target_return: Annual minimum-acceptable return for downside metrics.
                Must be greater than -100%.
            include_benchmark_metrics: When `metrics` is None and a benchmark is
                supplied, append the benchmark-relative metric set.

        Raises:
            TypeError: If `returns` or `benchmark` is not a Series or array, or
                an entry in `metrics` is not a :class:`BaseMetric`.
            ValueError: If a parameter is out of range, an array is not 1-D,
                positional lengths differ, a return is below -100%, or two
                metrics share an output name.

        Example:
            >>> engine = PortfolioMetrics(np.array([0.01, -0.01, 0.02]))
            >>> engine
            PortfolioMetrics(n=3, af=252, rf=0.0000, metrics=21)
        """
        if isinstance(metrics, BaseMetric):
            raise TypeError("metrics must be a sequence of BaseMetric instances, not a single metric.")

        selected = list(metrics) if metrics is not None else standard_metrics()
        if metrics is None and benchmark is not None and include_benchmark_metrics:
            selected.extend(benchmark_metrics())

        self._context: ReturnSeries = ReturnSeries.from_inputs(
            returns,
            return_type=return_type,
            benchmark=benchmark,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
            target_return=target_return,
        )
        self._metrics: list[BaseMetric] = []
        self._outputs: dict[str, tuple[BaseMetric, str | None]] = {}
        for metric in selected:
            self._register(metric)
        self._results: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Construction and registration
    # ------------------------------------------------------------------

    def _register(self, metric: BaseMetric) -> None:
        """Validate and append one metric instance."""
        if not isinstance(metric, BaseMetric):
            raise TypeError(f"metrics must be BaseMetric instances, got {type(metric).__name__}.")
        metric.validate()
        names = metric.output_names()
        clashes = sorted(set(names) & set(self._outputs))
        if clashes:
            raise ValueError(f"duplicate metric output name(s): {', '.join(clashes)}")
        self._metrics.append(metric)
        for name in names:
            self._outputs[name] = (metric, name if metric.kind == "stats" else None)
        self._results = None

    def add_metric(self, metric: BaseMetric) -> PortfolioMetrics:
        """Register a metric after construction and invalidate cached results.

        Args:
            metric: The metric instance to append.

        Returns:
            This aggregator, so calls can be chained.

        Raises:
            TypeError: If `metric` is not a :class:`BaseMetric`.
            ValueError: If its output name duplicates an existing metric.

        Example:
            >>> engine = PortfolioMetrics(pd.Series([0.01, 0.02]), metrics=[])
            >>> engine.add_metric(TotalReturn()) is engine
            True
        """
        self._register(metric)
        return self

    def remove_metric(self, name: str) -> PortfolioMetrics:
        """Unregister every metric whose name or output row matches `name`.

        Args:
            name: The metric name (``metric.name``) or a multi-output row name.

        Returns:
            This aggregator, so calls can be chained.

        Raises:
            KeyError: If no registered metric matches `name`.
        """
        matches = {id(metric) for metric in self._metrics if name == metric.name}
        for output, (metric, _) in self._outputs.items():
            if output == name:
                matches.add(id(metric))
        if not matches:
            raise KeyError(f"no metric named {name!r} is registered.")
        self._metrics = [m for m in self._metrics if id(m) not in matches]
        self._outputs = {n: v for n, v in self._outputs.items() if id(v[0]) not in matches}
        self._results = None
        return self

    @property
    def metrics(self) -> tuple[BaseMetric, ...]:
        """The metrics currently registered, in evaluation order."""
        return tuple(self._metrics)

    # ------------------------------------------------------------------
    # Data context and sample metadata
    # ------------------------------------------------------------------

    @property
    def context(self) -> ReturnSeries:
        """The immutable data context shared with every metric."""
        return self._context

    @property
    def returns(self) -> pd.Series:
        """Cleaned simple returns: the series every metric is evaluated on."""
        return self._context.returns.rename("returns")

    @property
    def benchmark_returns(self) -> pd.Series | None:
        """Cleaned benchmark simple returns, or None when not supplied."""
        benchmark = self._context.benchmark
        return None if benchmark is None else benchmark.rename("benchmark")

    @property
    def n_observations(self) -> int:
        """Number of usable (non-missing) return observations."""
        return int(self._context.returns.size)

    @property
    def start(self) -> Hashable | None:
        """First observation label, or None for an empty sample."""
        index = self._context.returns.index
        return None if index.empty else index[0]

    @property
    def end(self) -> Hashable | None:
        """Last observation label, or None for an empty sample."""
        index = self._context.returns.index
        return None if index.empty else index[-1]

    @property
    def risk_free_rate(self) -> float:
        """Annual risk-free rate shared with every metric."""
        return self._context.risk_free_rate

    @property
    def periods_per_year(self) -> float:
        """Annualization factor shared with every metric."""
        return self._context.periods_per_year

    @property
    def target_return(self) -> float:
        """Annual minimum-acceptable return shared with every metric."""
        return self._context.target_return

    def __repr__(self) -> str:
        """Return a compact description of the configured sample and metric count."""
        return (
            f"{type(self).__name__}(n={self.n_observations}, "
            f"af={self.periods_per_year:g}, rf={self.risk_free_rate:.4f}, "
            f"metrics={len(self._metrics)})"
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _evaluate(self) -> dict[str, Any]:
        """Run each metric once and flatten its outputs under their summary names.

        Scalar and series metrics are stored under ``metric.name``; ``kind="stats"``
        metrics contribute one entry per key of the mapping they return.
        """
        if self._results is not None:
            return self._results
        results: dict[str, Any] = {}
        for metric in self._metrics:
            value = metric.calculate(self._context)
            if metric.kind == "stats":
                results.update(value)
            else:
                results[metric.name] = value
        self._results = results
        return results

    def compute(self) -> dict[str, Any]:
        """Evaluate every registered metric.

        Each metric is called once per lifetime (results are cached until
        :meth:`add_metric` or :meth:`remove_metric` changes the set).

        Returns:
            Mapping from summary name to value, in registration order. Scalar
            metrics map to floats, ``kind="series"`` metrics to pandas Series,
            and ``kind="stats"`` metrics to one entry per output.
        """
        return dict(self._evaluate())

    def __getitem__(self, name: str) -> Any:
        """Return one metric result by its summary name."""
        return self._evaluate()[name]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self, *, decimals: int | None = None) -> pd.DataFrame:
        """Tabulate scalar metric results with their reporting category.

        Args:
            decimals: If given, round values to this many decimal places.

        Returns:
            DataFrame indexed by metric name with ``Category`` and ``Value``
            columns in registration order. Series-valued metrics are excluded
            because they do not fit a scalar table; request them from
            :meth:`compute` instead.

        Example:
            >>> engine = PortfolioMetrics(pd.Series([0.01, -0.02, 0.03]))
            >>> engine.summary().loc["Sharpe Ratio", "Category"]
            'risk-adjusted'
        """
        rows = [
            (metric.category, name, value)
            for name, (metric, _) in self._outputs.items()
            for value in [self._evaluate()[name]]
            if not isinstance(value, pd.Series)
        ]
        frame = pd.DataFrame(rows, columns=["Category", "Metric", "Value"]).set_index("Metric")
        frame.index.name = None
        if decimals is not None:
            frame["Value"] = frame["Value"].round(decimals)
        return frame

    def to_dict(self) -> dict[str, float]:
        """Return every scalar metric as a flat ``{name: value}`` dictionary."""
        return {
            name: value
            for name, value in self._evaluate().items()
            if not isinstance(value, pd.Series)
        }

    # ------------------------------------------------------------------
    # Convenience accessors (thin wrappers over the metric plugins)
    # ------------------------------------------------------------------

    @cached_property
    def _values(self) -> np.ndarray:
        """Return values as a cached contiguous float array."""
        return self._context.returns.to_numpy(dtype=float)

    @cached_property
    def equity_curve(self) -> pd.Series:
        """Growth of 1.0 invested at the first observation: ``cumprod(1 + r_t)``."""
        values = _core.equity_curve(self._values)
        return pd.Series(values, index=self._context.returns.index, name="equity")

    @cached_property
    def drawdown_series(self) -> pd.Series:
        """Fractional drawdown from the running high-water mark at each observation."""
        _, _, drawdown = _core.drawdown_path(self._values)
        return pd.Series(drawdown[1:], index=self._context.returns.index, name="drawdown")

    @cached_property
    def max_drawdown_stats(self) -> DrawdownStats:
        """Maximum drawdown together with peak, trough, recovery, and durations."""
        return _core.drawdown_stats(self._values, self._context.returns.index)

    @property
    def total_return(self) -> float:
        """Cumulative simple return: :class:`TotalReturn`."""
        return TotalReturn().calculate(self._context)

    @property
    def annualized_return(self) -> float:
        """Compound annual growth rate: :class:`AnnualizedReturn`."""
        return AnnualizedReturn().calculate(self._context)

    @property
    def cagr(self) -> float:
        """Alias of :attr:`annualized_return`."""
        return self.annualized_return

    @property
    def annualized_volatility(self) -> float:
        """Annualized standard deviation: :class:`Volatility`."""
        return Volatility().calculate(self._context)

    @property
    def downside_deviation(self) -> float:
        """Annualized target shortfall: :class:`DownsideDeviation`."""
        return DownsideDeviation().calculate(self._context)

    @property
    def sharpe_ratio(self) -> float:
        """Sharpe ratio: :class:`SharpeRatio`."""
        return SharpeRatio().calculate(self._context)

    @property
    def sortino_ratio(self) -> float:
        """Sortino ratio: :class:`SortinoRatio`."""
        return SortinoRatio().calculate(self._context)

    @property
    def calmar_ratio(self) -> float:
        """Calmar ratio: :class:`CalmarRatio`."""
        return CalmarRatio().calculate(self._context)

    @property
    def beta(self) -> float:
        """OLS market sensitivity: :class:`Beta`."""
        return Beta().calculate(self._context)

    @property
    def alpha(self) -> float:
        """Annualized Jensen's alpha: :class:`Alpha`."""
        return Alpha().calculate(self._context)

    @property
    def tracking_error(self) -> float:
        """Active-return volatility: :class:`TrackingError`."""
        return TrackingError().calculate(self._context)

    @property
    def information_ratio(self) -> float:
        """Active return over tracking error: :class:`InformationRatio`."""
        return InformationRatio().calculate(self._context)

    @property
    def skewness(self) -> float:
        """Sample skewness: :class:`Skewness`."""
        return Skewness().calculate(self._context)

    @property
    def excess_kurtosis(self) -> float:
        """Sample excess kurtosis: :class:`ExcessKurtosis`."""
        return ExcessKurtosis().calculate(self._context)

    @property
    def max_drawdown(self) -> float:
        """Deepest decline: :class:`MaxDrawdown`."""
        return MaxDrawdown().calculate(self._context)

    def omega_ratio(self, threshold: float | None = None) -> float:
        """Omega ratio at an annual threshold: :class:`OmegaRatio`."""
        return float(OmegaRatio(threshold).calculate(self._context))

    def value_at_risk(self, confidence: float = 0.95, method: str = "historical") -> float:
        """Value at Risk: :class:`ValueAtRisk`.

        Args:
            confidence: Confidence level in (0, 1).
            method: ``"historical"`` or ``"parametric"``; validated by
                :class:`ValueAtRisk`.
        """
        return float(ValueAtRisk(confidence, method).calculate(self._context))  # type: ignore[arg-type]

    def conditional_value_at_risk(self, confidence: float = 0.95, method: str = "historical") -> float:
        """Expected shortfall: :class:`ConditionalValueAtRisk`.

        Args:
            confidence: Confidence level in (0, 1).
            method: ``"historical"`` or ``"parametric"``; validated by
                :class:`ConditionalValueAtRisk`.
        """
        return float(ConditionalValueAtRisk(confidence, method).calculate(self._context))  # type: ignore[arg-type]


if __name__ == "__main__":
    # Dummy data: 5 years of daily returns from a descriptive market model.
    # One generator drives both draws so the portfolio and benchmark stay paired.
    rng = np.random.default_rng(1)
    periods = 1_260
    dates = pd.bdate_range("2020-01-01", periods=periods)
    market = rng.normal(0.0004, 0.011, periods)
    portfolio = 1.1 * market + rng.normal(0.0001, 0.008, periods)

    engine = PortfolioMetrics(
        pd.Series(portfolio, index=dates),
        benchmark=pd.Series(market, index=dates),
        risk_free_rate=0.04,
        periods_per_year=252,
        target_return=0.0,
        metrics=[
            AnnualizedReturn(),
            Volatility(),
            SharpeRatio(),
            SortinoRatio(),
            MaxDrawdown(),
            DrawdownDuration(),
            ValueAtRisk(confidence=0.95),
            ValueAtRisk(confidence=0.99, method="parametric"),
            Alpha(),
            Beta(),
        ],
    )
    engine.add_metric(InformationRatio())
    print(engine)
    print(engine.summary(decimals=4).to_string())
    print()
    print(engine.max_drawdown_stats)
