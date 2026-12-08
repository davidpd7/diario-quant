"""Tests for the plugin architecture: BaseMetric, ReturnSeries, and metric classes."""

import inspect
from abc import ABC

import numpy as np
import pandas as pd
import pytest

from metrics import _core
from metrics.base import BaseMetric, ReturnSeries
from metrics.benchmark import Alpha, Beta, InformationRatio, TrackingError
from metrics.distribution import ExcessKurtosis, Skewness
from metrics.drawdown import DrawdownDuration, DrawdownSeries, MaxDrawdown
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
from metrics.tail_risk import ConditionalValueAtRisk, ParametricValueAtRisk, ValueAtRisk


@pytest.fixture
def context() -> ReturnSeries:
    """A deterministic daily context with an index-aligned benchmark."""
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2021-01-01", periods=500)
    returns = pd.Series(rng.normal(0.0005, 0.012, 500), index=index)
    benchmark = pd.Series(rng.normal(0.0003, 0.010, 500), index=index)
    return ReturnSeries.from_inputs(
        returns,
        benchmark=benchmark,
        risk_free_rate=0.03,
        periods_per_year=252,
        target_return=0.01,
    )


# --------------------------------------------------------------------------- #
# BaseMetric contract
# --------------------------------------------------------------------------- #


class TestBaseMetricContract:
    """The abstract interface every metric must implement."""

    def test_base_metric_is_abstract(self):
        """Instantiating the ABC directly is impossible."""
        assert issubclass(BaseMetric, ABC)
        with pytest.raises(TypeError):
            BaseMetric()  # type: ignore[abstract]

    @pytest.mark.parametrize("member", ["name", "calculate"])
    def test_required_members_are_abstract(self, member):
        """Both the name property and calculate are declared abstract."""
        assert member in BaseMetric.__abstractmethods__

    def test_subclass_without_calculate_is_abstract(self):
        """Omitting calculate keeps the subclass abstract."""

        class Incomplete(BaseMetric):
            @property
            def name(self) -> str:
                return "incomplete"

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_subclass_without_name_is_abstract(self):
        """Omitting the name property keeps the subclass abstract."""

        class Incomplete(BaseMetric):
            def calculate(self, context):
                return 1.0

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_minimal_subclass_works(self):
        """A complete subclass is instantiable and callable."""

        class HasOne(BaseMetric):
            @property
            def name(self) -> str:
                return "has_one"

            def calculate(self, context):
                return 1.0

        assert HasOne().calculate(None) == 1.0
        assert HasOne().name == "has_one"

    def test_default_metadata(self):
        """Undeclared metadata has documented defaults."""
        class HasOne(BaseMetric):
            @property
            def name(self) -> str:
                return "has_one"

            def calculate(self, context):
                return 1.0

        metric = HasOne()
        assert (metric.kind, metric.category, metric.unit) == ("scalar", "general", "ratio")
        assert metric.higher_is_better is None
        assert metric.requires_benchmark() is False
        assert metric.output_names() == ["has_one"]
        metric.validate()

    def test_all_metric_classes_declare_a_name_of_the_documented_type(self):
        """Every concrete metric exposes a non-empty string name."""
        for metric in _all_metrics():
            assert isinstance(metric.name, str) and metric.name
            assert inspect.isclass(type(metric))


def _all_metrics() -> list[BaseMetric]:
    """Instantiate one of every concrete metric in the module set."""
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
        DrawdownSeries(),
        Skewness(),
        ExcessKurtosis(),
        ValueAtRisk(),
        ConditionalValueAtRisk(),
        Beta(),
        Alpha(),
        TrackingError(),
        InformationRatio(),
    ]


# --------------------------------------------------------------------------- #
# ReturnSeries context
# --------------------------------------------------------------------------- #


class TestReturnSeries:
    """Validation, cleaning, and derived accessors of the data context."""

    def test_cleans_missing_and_infinite_values(self):
        """NaN and infinities are removed before metrics see the data."""
        context = ReturnSeries.from_inputs(pd.Series([0.01, np.nan, 0.02, np.inf, -np.inf, 0.03]))

        np.testing.assert_allclose(context.returns.to_numpy(), [0.01, 0.02, 0.03])

    def test_converts_log_returns_to_simple(self):
        """Log input is converted once, at the context boundary."""
        simple = pd.Series([0.01, -0.02, 0.03])

        context = ReturnSeries.from_inputs(np.log1p(simple), return_type="log")

        np.testing.assert_allclose(context.returns.to_numpy(), simple.to_numpy())

    def test_periodic_conversions_are_geometric(self):
        """Annual rates are de-annualized geometrically, not divided by af."""
        context = ReturnSeries.from_inputs(np.array([0.01]), risk_free_rate=0.05, target_return=0.02)

        assert context.risk_free_periodic() == pytest.approx((1.05) ** (1 / 252) - 1)
        assert context.target_periodic() == pytest.approx((1.02) ** (1 / 252) - 1)

    def test_index_aligned_benchmark_keeps_the_overlap(self):
        """A Series benchmark covering a subset is inner-joined."""
        index = pd.bdate_range("2024-01-01", periods=10)
        returns = pd.Series(np.zeros(10), index=index)
        benchmark = pd.Series(np.zeros(6), index=index[4:])

        context = ReturnSeries.from_inputs(returns, benchmark=benchmark)

        assert context.returns.size == 6
        assert context.benchmark is not None

    def test_positional_benchmark_must_match_length(self):
        """Array inputs are paired positionally and rejected on mismatch."""
        with pytest.raises(ValueError, match="benchmark has 2 observations but returns has 3"):
            ReturnSeries.from_inputs(np.zeros(3), benchmark=np.zeros(2))

    def test_positional_pairing_drops_rows_jointly(self):
        """Cleaning must not desynchronize portfolio and benchmark rows."""
        context = ReturnSeries.from_inputs(
            np.array([0.01, np.nan, 0.03]),
            benchmark=np.array([0.01, 0.50, 0.03]),
        )

        assert context.benchmark is not None
        np.testing.assert_allclose(context.benchmark.to_numpy(), [0.01, 0.03])

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"return_type": "net"}, "return_type must be"),
            ({"periods_per_year": -1}, "periods_per_year must be"),
            ({"risk_free_rate": -1.0}, "risk_free_rate must be"),
            ({"target_return": -1.0}, "target_return must be"),
        ],
    )
    def test_rejects_invalid_configuration(self, kwargs, message):
        """Bad configuration fails at context construction."""
        with pytest.raises(ValueError, match=message):
            ReturnSeries.from_inputs(np.array([0.01]), **kwargs)

    def test_rejects_returns_below_minus_one(self):
        """A simple return below -100% is not a valid portfolio return."""
        with pytest.raises(ValueError, match="greater than -100%"):
            ReturnSeries.from_inputs(pd.Series([0.01, -1.5]))

    def test_with_benchmark_span_returns_aligned_arrays(self):
        """Aligned arrays are the interface benchmark metrics consume."""
        context = ReturnSeries.from_inputs(
            pd.Series([0.01, 0.02], index=[0, 1]),
            benchmark=pd.Series([0.00, 0.03], index=[0, 1]),
        )

        pair = context.with_benchmark_span()

        assert pair is not None
        np.testing.assert_allclose(pair[0], [0.01, 0.02])
        np.testing.assert_allclose(pair[1], [0.00, 0.03])

    def test_with_benchmark_span_is_none_without_benchmark(self):
        """The accessor mirrors benchmark availability."""
        assert ReturnSeries.from_inputs(np.array([0.01])).with_benchmark_span() is None

    def test_context_is_frozen(self, context):
        """The context is immutable, so metrics cannot corrupt shared state."""
        with pytest.raises(Exception):
            context.risk_free_rate = 0.5


# --------------------------------------------------------------------------- #
# Standalone metric correctness
# --------------------------------------------------------------------------- #


class TestMetricCorrectness:
    """Each metric equals the shared kernel it delegates to."""

    @pytest.mark.parametrize(
        "metric, expected",
        [
            (ObservationCount(), lambda c: float(c.returns.size)),
            (TotalReturn(), lambda c: float(np.prod(1 + c.returns.to_numpy()) - 1)),
            (AnnualizedReturn(), lambda c: _core.cagr(c.returns.to_numpy(), c.periods_per_year)),
            (Volatility(), lambda c: _core.volatility(c.returns.to_numpy(), c.periods_per_year)),
            (
                DownsideDeviation(),
                lambda c: _core.downside_deviation(
                    c.returns.to_numpy(), c.target_periodic(), c.periods_per_year
                ),
            ),
            (MaxDrawdown(), lambda c: _core.drawdown_stats(c.returns.to_numpy(), c.returns.index).max_drawdown),
            (Skewness(), lambda c: _core.skewness(c.returns.to_numpy())),
            (ExcessKurtosis(), lambda c: _core.excess_kurtosis(c.returns.to_numpy())),
            (Beta(), lambda c: _core.beta(*c.with_benchmark_span())),
            (TrackingError(), lambda c: _core.tracking_error(*c.with_benchmark_span(), c.periods_per_year)),
            (
                InformationRatio(),
                lambda c: _core.information_ratio(*c.with_benchmark_span(), c.periods_per_year),
            ),
            (
                Alpha(),
                lambda c: _core.alpha(
                    *c.with_benchmark_span(), c.risk_free_periodic(), c.periods_per_year
                ),
            ),
        ],
    )
    def test_matches_kernel(self, context, metric, expected):
        """The class is a thin, stateless wrapper over one formula."""
        assert metric.calculate(context) == pytest.approx(expected(context))

    def test_metrics_are_stateless_across_contexts(self):
        """The same instance can be reused for different samples."""
        metric = SharpeRatio()
        first = ReturnSeries.from_inputs(pd.Series([0.01, -0.02, 0.03]))
        second = ReturnSeries.from_inputs(pd.Series([0.005, 0.005]))

        assert np.isfinite(metric.calculate(first))
        assert np.isnan(metric.calculate(second))  # zero volatility
        assert metric.calculate(first) == metric.calculate(first)


# --------------------------------------------------------------------------- #
# Ratio metric parameters
# --------------------------------------------------------------------------- #


class TestRatioParameters:
    """Parameterized metrics expose and validate their configuration."""

    def test_omega_uses_context_risk_free_by_default(self, context):
        """Without a threshold, Omega anchors on the shared risk-free rate."""
        assert OmegaRatio().calculate(context) == pytest.approx(_core.safe_ratio(
            np.clip(context.returns.to_numpy() - context.risk_free_periodic(), 0, None).sum(),
            -np.clip(context.returns.to_numpy() - context.risk_free_periodic(), None, 0).sum(),
        ))

    def test_omega_threshold_changes_the_result_and_name(self, context):
        """A custom threshold is reflected in both the value and the summary label."""
        default = OmegaRatio().calculate(context)
        custom = OmegaRatio(threshold=0.10)

        assert custom.calculate(context) != pytest.approx(default)
        assert custom.name == "Omega Ratio (10.00%)"

    def test_omega_rejects_invalid_threshold(self):
        """A threshold at or below -100% is meaningless."""
        with pytest.raises(ValueError, match="threshold must be a finite number greater than -1"):
            OmegaRatio(threshold=-1.0)

    @pytest.mark.parametrize(
        "factory",
        [
            pytest.param(lambda: ValueAtRisk(0.0), id="var-zero"),
            pytest.param(lambda: ValueAtRisk(1.0), id="var-one"),
            pytest.param(lambda: ValueAtRisk(0.95, "bootstrap"), id="var-method"),
            pytest.param(lambda: ConditionalValueAtRisk(1.5), id="cvar-range"),
            pytest.param(lambda: ConditionalValueAtRisk(0.95, "bootstrap"), id="cvar-method"),
        ],
    )
    def test_tail_metrics_validate_configuration_eagerly(self, factory):
        """Tail-risk parameters are rejected at construction, not on calculate."""
        with pytest.raises(ValueError):
            factory()

    def test_tail_metric_values_and_labels(self, context):
        """VaR/CVaR labels encode confidence and method; values match the kernels."""
        values = context.returns.to_numpy()

        historical = ValueAtRisk(0.99)
        parametric = ConditionalValueAtRisk(0.95, "parametric")

        assert historical.name == "VaR 99% (historical)"
        assert parametric.name == "CVaR 95% (parametric)"
        assert historical.calculate(context) == pytest.approx(_core.historical_var(values, 0.99))
        assert parametric.calculate(context) == pytest.approx(_core.parametric_cvar(values, 0.95))

    def test_parametric_convenience_class(self):
        """The subclass fixes the method without changing behaviour."""
        metric = ParametricValueAtRisk(0.99)

        assert metric.method == "parametric"
        assert metric.name == "VaR 99% (parametric)"


# --------------------------------------------------------------------------- #
# Multi-output and series metrics
# --------------------------------------------------------------------------- #


class TestMetricKinds:
    """Drawdown duration emits several rows; the drawdown series emits a Series."""

    def test_drawdown_duration_reports_three_rows(self, context):
        """The stats metric declares and returns the same three outputs."""
        metric = DrawdownDuration()
        result = metric.calculate(context)

        assert metric.kind == "stats"
        assert list(result) == metric.output_names()
        assert len(metric.output_names()) == 3

    def test_drawdown_duration_values_match_the_kernel(self, context):
        """Duration outputs are the kernel's period counts."""
        stats = _core.drawdown_stats(context.returns.to_numpy(), context.returns.index)
        result = DrawdownDuration().calculate(context)

        assert result["Max Drawdown Decline (periods)"] == float(stats.decline_periods)
        assert result["Max Drawdown Recovery (periods)"] == pytest.approx(stats.recovery_periods, nan_ok=True)
        assert result["Max Drawdown Underwater (periods)"] == pytest.approx(stats.underwater_periods, nan_ok=True)

    def test_drawdown_series_is_indexed_like_the_returns(self, context):
        """The series metric returns one drawdown per observation."""
        series = DrawdownSeries().calculate(context)

        assert isinstance(series, pd.Series)
        pd.testing.assert_index_equal(series.index, context.returns.index)

    def test_drawdown_series_minimum_is_the_max_drawdown(self, context):
        """The path and the scalar metric agree."""
        assert DrawdownSeries().calculate(context).min() == pytest.approx(MaxDrawdown().calculate(context))
