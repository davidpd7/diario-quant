"""Tests for the PortfolioMetrics aggregator: injection, execution, and reporting."""

import numpy as np
import pandas as pd
import pytest

from metrics.base import BaseMetric
from metrics.benchmark import Alpha, Beta, InformationRatio, TrackingError
from metrics.drawdown import DrawdownDuration, DrawdownSeries, MaxDrawdown
from metrics.performance import SharpeRatio, TotalReturn
from metrics.portfolio_metrics import DEFAULT_METRICS, PortfolioMetrics, standard_metrics
from metrics.tail_risk import ValueAtRisk


@pytest.fixture
def returns() -> pd.Series:
    """A deterministic daily return series."""
    rng = np.random.default_rng(11)
    return pd.Series(
        rng.normal(0.0005, 0.012, 300),
        index=pd.bdate_range("2022-01-03", periods=300),
    )


@pytest.fixture
def benchmark(returns) -> pd.Series:
    """A benchmark aligned to the returns fixture."""
    rng = np.random.default_rng(12)
    return pd.Series(rng.normal(0.0003, 0.010, 300), index=returns.index)


class SpyMetric(BaseMetric):
    """Count how many times calculate is invoked."""

    category = "test"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> str:
        return "spy"

    def calculate(self, context):
        self.calls += 1
        return float(context.returns.size)


class SeriesMetric(BaseMetric):
    """A metric that returns a full series rather than a scalar."""

    kind = "series"
    category = "test"

    @property
    def name(self) -> str:
        return "returns series"

    def calculate(self, context):
        return context.returns.copy()


class TestMetricInjection:
    """Constructor injection and default metric selection."""

    def test_evaluates_only_injected_metrics(self, returns):
        """Only the injected metrics appear in the results."""
        engine = PortfolioMetrics(returns, metrics=[SharpeRatio(), MaxDrawdown()])

        assert list(engine.compute()) == ["Sharpe Ratio", "Max Drawdown"]

    def test_preserves_registration_order(self, returns):
        """Results follow the order of the injected sequence."""
        metrics = [MaxDrawdown(), TotalReturn(), SharpeRatio()]

        assert list(PortfolioMetrics(returns, metrics=metrics).compute()) == [m.name for m in metrics]

    def test_default_metric_list_is_used_when_none_given(self, returns):
        """Omitting metrics selects the standard set."""
        engine = PortfolioMetrics(returns)

        assert [m.name for m in engine.metrics] == [m.name for m in DEFAULT_METRICS]

    def test_default_includes_benchmark_metrics_only_with_a_benchmark(self, returns, benchmark):
        """Benchmark metrics are appended automatically when a benchmark exists."""
        without = PortfolioMetrics(returns)
        with_benchmark = PortfolioMetrics(returns, benchmark=benchmark)

        assert "Beta" not in without.compute()
        assert {"Beta", "Alpha (annualized)", "Tracking Error", "Information Ratio"} <= set(
            with_benchmark.compute()
        )

    def test_benchmark_metrics_can_be_disabled(self, returns, benchmark):
        """The automatic benchmark set is opt-out."""
        engine = PortfolioMetrics(returns, benchmark=benchmark, include_benchmark_metrics=False)

        assert "Beta" not in engine.compute()

    def test_accepts_any_iterable_of_metrics(self, returns):
        """A generator is consumed once and materialized."""
        engine = PortfolioMetrics(returns, metrics=(m for m in [TotalReturn(), SharpeRatio()]))

        assert len(engine.metrics) == 2

    def test_metric_instances_are_stored_not_copied(self, returns):
        """Identity is preserved so callers can inspect their own instances."""
        metric = SharpeRatio()

        engine = PortfolioMetrics(returns, metrics=[metric])

        assert engine.metrics[0] is metric

    def test_single_metric_instead_of_sequence_is_rejected(self, returns):
        """Passing a metric directly is a common mistake and is reported clearly."""
        with pytest.raises(TypeError, match="not a single metric"):
            PortfolioMetrics(returns, metrics=SharpeRatio())

    def test_non_metric_entry_is_rejected(self, returns):
        """Arbitrary objects cannot be registered."""
        with pytest.raises(TypeError, match="must be BaseMetric instances"):
            PortfolioMetrics(returns, metrics=[object()])

    def test_duplicate_output_names_are_rejected(self, returns):
        """Ambiguous summaries are prevented at registration."""
        with pytest.raises(ValueError, match="duplicate metric output name"):
            PortfolioMetrics(returns, metrics=[SharpeRatio(), SharpeRatio()])

    def test_metric_level_validation_surfaces_at_registration(self, returns):
        """Invalid metric configuration fails when the metric is registered."""
        with pytest.raises(ValueError, match="confidence must be in"):
            PortfolioMetrics(returns, metrics=[ValueAtRisk(1.5)])

    def test_metrics_property_is_a_read_only_tuple(self, returns):
        """The registry cannot be mutated behind the aggregator's back."""
        engine = PortfolioMetrics(returns, metrics=[TotalReturn()])

        assert isinstance(engine.metrics, tuple)
        with pytest.raises(AttributeError):
            engine.metrics = ()  # type: ignore[misc]


class TestDynamicManagement:
    """Post-construction add and remove."""

    def test_add_metric_extends_the_results(self, returns):
        """A metric added later appears in subsequent computations."""
        engine = PortfolioMetrics(returns, metrics=[TotalReturn()])

        engine.add_metric(MaxDrawdown())

        assert list(engine.compute()) == ["Total Return", "Max Drawdown"]

    def test_add_metric_returns_self_for_chaining(self, returns):
        """Chaining is supported."""
        engine = PortfolioMetrics(returns, metrics=[])

        assert engine.add_metric(TotalReturn()).add_metric(MaxDrawdown()) is engine

    def test_add_metric_invalidates_cache(self, returns):
        """Cached results must not leak stale metric sets."""
        engine = PortfolioMetrics(returns, metrics=[TotalReturn()])
        engine.compute()

        engine.add_metric(MaxDrawdown())

        assert "Max Drawdown" in engine.compute()

    def test_add_metric_rejects_duplicates(self, returns):
        """A duplicate name is refused with a clear error."""
        engine = PortfolioMetrics(returns, metrics=[SharpeRatio()])

        with pytest.raises(ValueError, match="duplicate metric output name"):
            engine.add_metric(SharpeRatio())

    def test_add_metric_rejects_non_metrics(self, returns):
        """Only BaseMetric instances are accepted."""
        with pytest.raises(TypeError):
            PortfolioMetrics(returns, metrics=[]).add_metric("Sharpe")

    def test_remove_metric_by_name(self, returns):
        """Removing by summary name drops exactly that metric."""
        engine = PortfolioMetrics(returns, metrics=[SharpeRatio(), MaxDrawdown()])

        engine.remove_metric("Sharpe Ratio")

        assert [m.name for m in engine.metrics] == ["Max Drawdown"]

    def test_remove_multi_output_metric_by_row_name(self, returns):
        """A multi-output metric can be addressed by one of its rows."""
        engine = PortfolioMetrics(returns, metrics=[DrawdownDuration(), TotalReturn()])

        engine.remove_metric("Max Drawdown Recovery (periods)")

        assert [m.name for m in engine.metrics] == ["Total Return"]

    def test_remove_unknown_metric_raises(self, returns):
        """Removing something absent is an explicit error."""
        with pytest.raises(KeyError, match="no metric named"):
            PortfolioMetrics(returns, metrics=[TotalReturn()]).remove_metric("Omega Ratio")


class TestExecution:
    """compute() semantics: caching, ordering, and payload types."""

    def test_compute_returns_a_new_dict_each_call(self, returns):
        """Callers cannot corrupt the internal cache by mutating the result."""
        engine = PortfolioMetrics(returns, metrics=[TotalReturn()])
        first = engine.compute()
        first["Total Return"] = 999.0

        assert engine.compute()["Total Return"] != 999.0

    def test_each_metric_runs_at_most_once(self, returns):
        """Caching prevents repeated expensive calculations."""
        spy = SpyMetric()
        engine = PortfolioMetrics(returns, metrics=[spy])

        engine.compute()
        engine.compute()
        engine.to_dict()

        assert spy.calls == 1

    def test_compute_matches_convenience_properties(self, returns, benchmark):
        """The plugin engine and the property API agree exactly."""
        engine = PortfolioMetrics(
            returns,
            benchmark=benchmark,
            metrics=standard_metrics() + [Beta(), Alpha(), TrackingError(), InformationRatio()],
        )
        computed = engine.compute()

        assert computed["Sharpe Ratio"] == engine.sharpe_ratio
        assert computed["Annualized Return (CAGR)"] == engine.annualized_return
        assert computed["Max Drawdown"] == engine.max_drawdown
        assert computed["Beta"] == engine.beta
        assert computed["Information Ratio"] == engine.information_ratio

    def test_getitem_returns_a_single_metric(self, returns):
        """Results can be addressed by summary name."""
        engine = PortfolioMetrics(returns, metrics=[SharpeRatio()])

        assert engine["Sharpe Ratio"] == engine.sharpe_ratio

    def test_series_metrics_return_a_series(self, returns):
        """Time-varying metrics keep their full output in compute()."""
        engine = PortfolioMetrics(returns, metrics=[DrawdownSeries()])

        result = engine.compute()["Drawdown Series"]

        assert isinstance(result, pd.Series)
        pd.testing.assert_index_equal(result.index, returns.index)


class TestReporting:
    """summary()/to_dict() formatting and row selection."""

    def test_summary_has_category_and_value_columns(self, returns):
        """The scalar table has the documented schema."""
        frame = PortfolioMetrics(returns, metrics=[SharpeRatio(), MaxDrawdown()]).summary()

        assert list(frame.columns) == ["Category", "Value"]
        assert frame.index.tolist() == ["Sharpe Ratio", "Max Drawdown"]

    def test_summary_categories_come_from_the_metrics(self, returns):
        """Category metadata is delegated to each metric class."""
        frame = PortfolioMetrics(returns, metrics=[SharpeRatio(), MaxDrawdown()]).summary()

        assert frame.loc["Sharpe Ratio", "Category"] == "risk-adjusted"
        assert frame.loc["Max Drawdown", "Category"] == "drawdown"

    def test_summary_expands_multi_output_metrics(self, returns):
        """A stats metric contributes one row per output."""
        frame = PortfolioMetrics(returns, metrics=[DrawdownDuration()]).summary()

        assert frame.index.tolist() == DrawdownDuration().output_names()

    def test_summary_excludes_series_metrics(self, returns):
        """Series outputs are not silently coerced into the scalar table."""
        frame = PortfolioMetrics(returns, metrics=[DrawdownSeries(), TotalReturn()]).summary()

        assert "Drawdown Series" not in frame.index
        assert "Total Return" in frame.index

    def test_summary_decimals_rounds_values(self, returns):
        """The decimals argument rounds only the value column."""
        frame = PortfolioMetrics(returns, metrics=[SharpeRatio()]).summary(decimals=4)

        assert frame["Value"].round(4).equals(frame["Value"])

    def test_to_dict_is_scalar_only(self, returns):
        """Series-valued metrics are excluded from the flat dictionary."""
        engine = PortfolioMetrics(returns, metrics=[DrawdownSeries(), TotalReturn()])

        assert list(engine.to_dict()) == ["Total Return"]

    def test_summary_on_default_metrics_covers_required_rows(self, returns, benchmark):
        """The default configuration reports every documented metric family."""
        frame = PortfolioMetrics(returns, benchmark=benchmark).summary()

        assert {
            "Observations",
            "Total Return",
            "Annualized Return (CAGR)",
            "Annualized Volatility",
            "Sharpe Ratio",
            "Sortino Ratio",
            "Calmar Ratio",
            "Omega Ratio",
            "Max Drawdown",
            "Skewness",
            "Excess Kurtosis",
            "VaR 95% (historical)",
            "CVaR 99% (parametric)",
            "Beta",
            "Alpha (annualized)",
            "Tracking Error",
            "Information Ratio",
        } <= set(frame.index)

    def test_empty_metric_list_yields_empty_outputs(self, returns):
        """An aggregator without metrics is valid for incremental assembly."""
        engine = PortfolioMetrics(returns, metrics=[])

        assert engine.compute() == {}
        assert engine.summary().empty


class TestEdgeCases:
    """Empty and constant samples remain safe through the aggregator."""

    def test_empty_sample_runs_all_metrics(self):
        """Every default metric degrades to NaN rather than raising."""
        frame = PortfolioMetrics(pd.Series([], dtype=float)).summary()

        assert not frame.empty
        assert np.isnan(frame.loc["Sharpe Ratio", "Value"])

    def test_constant_sample_yields_nan_ratios(self):
        """Zero volatility produces NaN ratios via the aggregator."""
        frame = PortfolioMetrics(pd.Series([0.0] * 50)).summary()

        assert np.isnan(frame.loc["Sharpe Ratio", "Value"])
        assert frame.loc["Max Drawdown", "Value"] == 0.0

    def test_metadata_is_exposed(self, returns):
        """Sample bounds and the shared conventions are readable."""
        engine = PortfolioMetrics(returns, risk_free_rate=0.02, target_return=0.01)

        assert engine.n_observations == 300
        assert (engine.start, engine.end) == (returns.index[0], returns.index[-1])
        assert (engine.risk_free_rate, engine.target_return) == (0.02, 0.01)

    def test_observation_count_metric_matches_metadata(self, returns):
        """The sample metric and the metadata property cannot disagree."""
        assert PortfolioMetrics(returns)["Observations"] == float(PortfolioMetrics(returns).n_observations)

    def test_context_is_shared_not_rebuilt(self, returns):
        """One immutable context serves every metric."""
        engine = PortfolioMetrics(returns, metrics=[TotalReturn()])

        assert engine.context is engine.context
        assert isinstance(engine.context, object)
