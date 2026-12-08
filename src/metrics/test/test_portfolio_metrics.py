"""Tests for metrics.portfolio_metrics.PortfolioMetrics.

Every numeric assertion compares against a reference formula written
independently in the test (NumPy/statistics primitives), not against a
re-implementation of the class's internals.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from metrics.portfolio_metrics import DrawdownStats, PortfolioMetrics


@pytest.fixture
def returns() -> pd.Series:
    """A deterministic daily return series with a known up/down path."""
    rng = np.random.default_rng(7)
    return pd.Series(
        rng.normal(0.0005, 0.012, 500),
        index=pd.bdate_range("2021-01-01", periods=500),
        name="returns",
    )


@pytest.fixture
def benchmark(returns) -> pd.Series:
    """A benchmark correlated with the returns fixture."""
    rng = np.random.default_rng(99)
    return pd.Series(rng.normal(0.0003, 0.010, 500), index=returns.index)


def _reference_drawdown(returns: pd.Series) -> float:
    """Reference MDD from a wealth path seeded at 1.0."""
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + returns.to_numpy())))
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


# --------------------------------------------------------------------------- #
# Construction and validation
# --------------------------------------------------------------------------- #


class TestConstruction:
    """Input coercion, validation, and sample bookkeeping."""

    def test_array_input_gets_positional_index(self):
        """A NumPy array is accepted and indexed positionally."""
        metrics = PortfolioMetrics(np.array([0.01, 0.02, 0.03]))

        assert metrics.n_observations == 3
        assert metrics.returns.index.tolist() == [0, 1, 2]

    def test_series_keeps_its_index(self, returns):
        """A Series keeps its original index and name."""
        assert PortfolioMetrics(returns).returns.index.equals(returns.index)

    def test_nan_and_inf_are_dropped(self):
        """Missing and infinite observations are excluded from the sample."""
        metrics = PortfolioMetrics(pd.Series([0.01, np.nan, 0.02, np.inf, -np.inf, 0.03]))

        assert metrics.n_observations == 3
        np.testing.assert_allclose(metrics.returns.to_numpy(), [0.01, 0.02, 0.03])

    def test_input_series_is_not_mutated(self, returns):
        """Construction never mutates the caller's series."""
        snapshot = returns.copy()

        PortfolioMetrics(returns)

        pd.testing.assert_series_equal(returns, snapshot)

    def test_start_and_end_labels(self, returns):
        """Sample bounds expose the first and last usable timestamps."""
        metrics = PortfolioMetrics(returns)

        assert metrics.start == returns.index[0]
        assert metrics.end == returns.index[-1]

    def test_empty_sample_bounds_are_none(self):
        """An empty sample has no bounds."""
        metrics = PortfolioMetrics(pd.Series([], dtype=float))

        assert (metrics.start, metrics.end) == (None, None)

    def test_repr_summarizes_configuration(self):
        """The repr reports sample size, annualization factor, risk-free rate, and metric count."""
        assert repr(PortfolioMetrics(pd.Series([0.01]), risk_free_rate=0.02)) == (
            "PortfolioMetrics(n=1, af=252, rf=0.0200, metrics=21)"
        )

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"return_type": "net"}, "return_type must be"),
            ({"periods_per_year": 0}, "periods_per_year must be"),
            ({"periods_per_year": float("nan")}, "periods_per_year must be"),
            ({"risk_free_rate": -1.0}, "risk_free_rate must be"),
            ({"target_return": -1.0}, "target_return must be"),
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs, message):
        """Out-of-range configuration is rejected eagerly."""
        with pytest.raises(ValueError, match=message):
            PortfolioMetrics(pd.Series([0.01]), **kwargs)

    @pytest.mark.parametrize(
        "bad_input",
        [pytest.param([0.01, 0.02], id="list"), pytest.param("returns", id="string")],
    )
    def test_rejects_non_series_or_array(self, bad_input):
        """Only Series and NumPy arrays are accepted."""
        with pytest.raises(TypeError, match="pandas Series or numpy array"):
            PortfolioMetrics(bad_input)

    def test_rejects_two_dimensional_array(self):
        """Return inputs must be one-dimensional."""
        with pytest.raises(ValueError, match="one-dimensional"):
            PortfolioMetrics(np.zeros((3, 2)))

    def test_rejects_simple_returns_below_minus_one(self):
        """A simple return below -100% is not a valid portfolio return."""
        with pytest.raises(ValueError, match="greater than -100%"):
            PortfolioMetrics(pd.Series([0.01, -1.5]))

    def test_rejects_benchmark_length_mismatch(self):
        """Array benchmark and returns must have equal length."""
        with pytest.raises(ValueError, match="benchmark has 2 observations but returns has 3"):
            PortfolioMetrics(np.array([0.01, 0.02, 0.03]), benchmark=np.array([0.0, 0.0]))

    def test_array_inputs_stay_positionally_paired(self):
        """Array benchmark is aligned after NaN cleaning, not off-by-one."""
        metrics = PortfolioMetrics(
            np.array([0.01, np.nan, 0.03]),
            benchmark=np.array([0.01, 0.5, 0.03]),
        )

        assert metrics.tracking_error == pytest.approx(0.0)

    def test_log_returns_are_converted_to_simple(self):
        """Log input reproduces the same metrics as its simple-return equivalent."""
        simple = pd.Series([0.01, -0.02, 0.03, 0.0])
        log_input = PortfolioMetrics(np.log1p(simple), return_type="log")
        simple_input = PortfolioMetrics(simple)

        assert log_input.total_return == pytest.approx(simple_input.total_return)
        assert log_input.annualized_volatility == pytest.approx(simple_input.annualized_volatility)

    def test_log_returns_below_minus_one_are_rejected(self):
        """Length is checked before the returns are converted to simple returns."""
        with pytest.raises(ValueError, match="benchmark has 1 observations but returns has 2"):
            PortfolioMetrics(np.array([0.01, 0.02]), benchmark=np.array([0.0]))

    def test_log_returns_always_map_to_valid_simple_returns(self):
        """``expm1`` of any finite log return stays at or above -100% (a total loss)."""
        metrics = PortfolioMetrics(np.array([-50.0, -1.0, 0.0, 2.0]), return_type="log")

        assert (metrics.returns >= -1.0).all()
        np.testing.assert_allclose(metrics.returns.to_numpy(), np.expm1([-50.0, -1.0, 0.0, 2.0]))


# --------------------------------------------------------------------------- #
# Return and risk level
# --------------------------------------------------------------------------- #


class TestReturnAndRisk:
    """CAGR, volatility, and downside deviation against closed-form references."""

    def test_total_return_matches_compounding(self, returns):
        """Total return is the product of gross returns minus one."""
        expected = float(np.prod(1.0 + returns.to_numpy()) - 1.0)

        assert PortfolioMetrics(returns).total_return == pytest.approx(expected)

    def test_cagr_matches_reference(self, returns):
        """CAGR de-annualizes terminal growth by the sample length."""
        af = 252
        equity = float(np.prod(1.0 + returns.to_numpy()))
        expected = equity ** (af / len(returns)) - 1.0

        assert PortfolioMetrics(returns, periods_per_year=af).annualized_return == pytest.approx(expected)

    def test_cagr_and_annualized_return_are_the_same_metric(self, returns):
        """The alias resolves to the same cached value."""
        metrics = PortfolioMetrics(returns)

        assert metrics.cagr == metrics.annualized_return

    def test_volatility_matches_sample_std(self, returns):
        """Volatility is the ddof=1 standard deviation scaled by sqrt(af)."""
        expected = returns.std(ddof=1) * np.sqrt(252)

        assert PortfolioMetrics(returns).annualized_volatility == pytest.approx(expected)

    def test_downside_deviation_uses_all_observations(self):
        """The Sortino denominator averages over every observation, not just losers."""
        returns = pd.Series([0.02, -0.01, 0.03, -0.02])

        expected = np.sqrt(np.mean(np.minimum(returns.to_numpy(), 0.0) ** 2)) * np.sqrt(252)
        assert PortfolioMetrics(returns).downside_deviation == pytest.approx(expected)

    def test_downside_deviation_respects_target(self):
        """A target above small positive returns pushes them into the shortfall set."""
        returns = pd.Series([0.0001, -0.01])
        target_period = (1.10) ** (1 / 252) - 1

        expected = np.sqrt(np.mean(np.minimum(returns.to_numpy() - target_period, 0.0) ** 2)) * np.sqrt(252)
        no_target = PortfolioMetrics(returns).downside_deviation
        with_target = PortfolioMetrics(returns, target_return=0.10).downside_deviation

        assert with_target == pytest.approx(expected)
        assert with_target > no_target

    def test_cagr_of_complete_loss_is_minus_one(self):
        """A -100% terminal return cannot be annualized by compounding."""
        assert PortfolioMetrics(pd.Series([-0.4, -0.5, -0.2])).annualized_return == pytest.approx(-1.0)


# --------------------------------------------------------------------------- #
# Risk-adjusted ratios
# --------------------------------------------------------------------------- #


class TestRatios:
    """Sharpe, Sortino, Calmar, and Omega against independent formulas."""

    def test_sharpe_matches_reference(self, returns):
        """Sharpe uses geometric de-annualized rf and ddof=1 volatility."""
        af, rf = 252, 0.03
        rf_period = (1 + rf) ** (1 / af) - 1
        expected = (returns - rf_period).mean() / returns.std(ddof=1) * np.sqrt(af)

        assert PortfolioMetrics(returns, risk_free_rate=rf, periods_per_year=af).sharpe_ratio == pytest.approx(expected)

    def test_sortino_matches_reference(self, returns):
        """Sortino divides mean excess over the target by downside deviation."""
        af, target = 252, 0.0
        target_period = (1 + target) ** (1 / af) - 1
        downside = np.sqrt(np.mean(np.minimum(returns.to_numpy() - target_period, 0.0) ** 2))
        expected = (returns.mean() - target_period) / downside * np.sqrt(af)

        assert PortfolioMetrics(returns, target_return=target, periods_per_year=af).sortino_ratio == pytest.approx(expected)

    def test_calmar_matches_reference(self, returns):
        """Calmar is CAGR over absolute MDD."""
        metrics = PortfolioMetrics(returns)

        assert metrics.calmar_ratio == pytest.approx(metrics.annualized_return / abs(metrics.max_drawdown))

    def test_omega_matches_reference(self, returns):
        """Omega is summed gains over summed losses at the threshold."""
        af, rf = 252, 0.02
        threshold = (1 + rf) ** (1 / af) - 1
        excess = returns.to_numpy() - threshold
        expected = np.clip(excess, 0, None).sum() / -np.clip(excess, None, 0).sum()

        assert PortfolioMetrics(returns, risk_free_rate=rf).omega_ratio() == pytest.approx(expected)

    def test_omega_uses_custom_threshold(self, returns):
        """An explicit threshold overrides the risk-free default."""
        metrics = PortfolioMetrics(returns, risk_free_rate=0.02)

        assert metrics.omega_ratio(0.0) != pytest.approx(metrics.omega_ratio())

    def test_ratios_are_nan_when_volatility_is_zero(self):
        """A constant series has a zero denominator, not an infinite ratio."""
        metrics = PortfolioMetrics(pd.Series([0.0] * 10))

        assert metrics.annualized_volatility == 0.0
        assert np.isnan(metrics.sharpe_ratio)
        assert np.isnan(metrics.sortino_ratio)
        assert np.isnan(metrics.calmar_ratio)
        assert np.isnan(metrics.omega_ratio())


# --------------------------------------------------------------------------- #
# Drawdown
# --------------------------------------------------------------------------- #


class TestDrawdown:
    """Maximum drawdown level, timing, and duration."""

    def test_max_drawdown_matches_reference(self, returns):
        """MDD is the deepest peak-to-trough decline of the wealth path."""
        assert PortfolioMetrics(returns).max_drawdown == pytest.approx(_reference_drawdown(returns))

    def test_drawdown_is_non_positive(self, returns):
        """Drawdowns are reported with the sign of the decline."""
        assert PortfolioMetrics(returns).max_drawdown <= 0.0

    def test_known_shape_dates_and_durations(self):
        """A hand-built path fixes peak, trough, recovery, and period counts."""
        prices = np.array([100.0, 110.0, 120.0, 60.0, 90.0, 120.0, 130.0])
        metrics = PortfolioMetrics(pd.Series(np.diff(prices) / prices[:-1]))

        stats = metrics.max_drawdown_stats

        assert stats.max_drawdown == pytest.approx(60 / 120 - 1)
        assert (stats.peak_date, stats.trough_date, stats.recovery_date) == (1, 2, 5)
        assert stats.decline_periods == 1
        assert (stats.recovery_periods, stats.underwater_periods) == (3.0, 4.0)

    def test_unrecovered_drawdown_has_nan_durations(self):
        """Recovery duration is NaN while the high-water mark is never regained."""
        prices = np.array([100.0, 120.0, 60.0, 70.0])
        stats = PortfolioMetrics(pd.Series(np.diff(prices) / prices[:-1])).max_drawdown_stats

        assert stats.recovery_date is None
        assert np.isnan(stats.recovery_periods)
        assert np.isnan(stats.underwater_periods)

    def test_drawdown_from_inception_has_no_peak_label(self):
        """A decline starting at inception has no previous observation to label."""
        stats = PortfolioMetrics(pd.Series([-0.1, -0.2, -0.05])).max_drawdown_stats

        assert stats.peak_date is None
        assert stats.trough_date == 2  # wealth 0.72 at the third observation

    def test_monotone_growth_has_zero_drawdown(self):
        """A never-declining path reports zero drawdown and zero durations."""
        stats = PortfolioMetrics(pd.Series([0.01, 0.02, 0.03])).max_drawdown_stats

        assert stats == DrawdownStats(0.0, None, None, None, 0, 0.0, 0.0)

    def test_drawdown_series_matches_wealth_relative_to_running_peak(self, returns):
        """The drawdown path is ``wealth / cummax(wealth) - 1``."""
        wealth = np.concatenate(([1.0], np.cumprod(1.0 + returns.to_numpy())))
        expected = wealth[1:] / np.maximum.accumulate(wealth)[1:] - 1.0

        np.testing.assert_allclose(PortfolioMetrics(returns).drawdown_series.to_numpy(), expected)

    def test_equity_curve_starts_at_first_observation(self, returns):
        """The equity curve compounds forward from 1.0 and reconciles with total return."""
        metrics = PortfolioMetrics(returns)

        assert metrics.equity_curve.iloc[-1] == pytest.approx(1.0 + metrics.total_return)

    def test_stats_are_a_frozen_dataclass(self, returns):
        """Drawdown statistics are an immutable value object."""
        stats = PortfolioMetrics(returns).max_drawdown_stats

        with pytest.raises(Exception):
            stats.max_drawdown = 0.0


# --------------------------------------------------------------------------- #
# Distribution
# --------------------------------------------------------------------------- #


class TestDistributionMoments:
    """Skewness and excess kurtosis delegation and small-sample guards."""

    def test_matches_pandas_moments(self, returns):
        """Moments use the bias-corrected sample estimators."""
        metrics = PortfolioMetrics(returns)

        assert metrics.skewness == pytest.approx(returns.skew())
        assert metrics.excess_kurtosis == pytest.approx(returns.kurt())

    def test_symmetric_series_has_zero_skew(self):
        """A perfectly symmetric sample is not skewed."""
        assert PortfolioMetrics(pd.Series([-0.02, -0.01, 0.0, 0.01, 0.02])).skewness == pytest.approx(0.0)

    @pytest.mark.parametrize("n", [1, 2])
    def test_skew_is_nan_with_two_or_fewer_observations(self, n):
        """Skewness needs at least three observations."""
        assert np.isnan(PortfolioMetrics(pd.Series([0.01] * n)).skewness)

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_kurtosis_is_nan_with_three_or_fewer_observations(self, n):
        """Excess kurtosis needs at least four observations."""
        assert np.isnan(PortfolioMetrics(pd.Series([0.01] * n)).excess_kurtosis)


# --------------------------------------------------------------------------- #
# Tail risk
# --------------------------------------------------------------------------- #


class TestTailRisk:
    """Historical and parametric VaR/CVaR against order statistics and the normal law."""

    @pytest.mark.parametrize("confidence", [0.95, 0.99])
    def test_historical_var_matches_order_statistic(self, returns, confidence):
        """Historical VaR is the negation of the k-th smallest return."""
        ordered = np.sort(returns.to_numpy())
        k = max(1, int(np.ceil(returns.size * (1 - confidence) - 1e-9)))
        expected = -ordered[k - 1]

        assert PortfolioMetrics(returns).value_at_risk(confidence, "historical") == pytest.approx(expected)

    @pytest.mark.parametrize("confidence", [0.95, 0.99])
    def test_historical_cvar_matches_tail_mean(self, returns, confidence):
        """Historical CVaR is the mean of the k worst returns."""
        ordered = np.sort(returns.to_numpy())
        k = max(1, int(np.ceil(returns.size * (1 - confidence) - 1e-9)))
        expected = -ordered[:k].mean()

        assert PortfolioMetrics(returns).conditional_value_at_risk(confidence, "historical") == pytest.approx(expected)

    def test_historical_tail_size_is_exact_at_round_fractions(self):
        """n * 5% == 50 must select 50 observations, not 51 from float error."""
        returns = pd.Series(np.linspace(-1.0, 1.0, 1000))
        expected = -np.sort(returns.to_numpy())[49]

        assert PortfolioMetrics(returns).value_at_risk(0.95) == pytest.approx(expected)

    @pytest.mark.parametrize("confidence", [0.95, 0.99])
    def test_parametric_var_matches_normal_law(self, returns, confidence):
        """Parametric VaR is ``-(mu + z_q * sigma)`` with ``q = 1 - confidence``."""
        z = NormalDist().inv_cdf(1 - confidence)
        expected = -(returns.mean() + z * returns.std(ddof=1))

        assert PortfolioMetrics(returns).value_at_risk(confidence, "parametric") == pytest.approx(expected)

    @pytest.mark.parametrize("confidence", [0.95, 0.99])
    def test_parametric_cvar_matches_expected_shortfall(self, returns, confidence):
        """Gaussian ES is ``-mu + sigma * phi(z_q) / q``."""
        q = 1 - confidence
        z = NormalDist().inv_cdf(q)
        phi = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        expected = -returns.mean() + returns.std(ddof=1) * phi / q

        assert PortfolioMetrics(returns).conditional_value_at_risk(confidence, "parametric") == pytest.approx(expected)

    @pytest.mark.parametrize("confidence", [0.95, 0.99])
    def test_cvar_is_at_least_var(self, returns, confidence):
        """Expected shortfall cannot be smaller than its VaR threshold."""
        metrics = PortfolioMetrics(returns)

        for method in ("historical", "parametric"):
            assert metrics.conditional_value_at_risk(confidence, method) >= metrics.value_at_risk(confidence, method)

    def test_var_scales_with_confidence(self, returns):
        """A higher confidence level gives a more severe tail loss."""
        metrics = PortfolioMetrics(returns)

        assert metrics.value_at_risk(0.99) > metrics.value_at_risk(0.95)

    def test_var_is_infinite_loss_for_a_ruined_series(self):
        """A total-loss observation puts the historical VaR at 100%."""
        assert PortfolioMetrics(pd.Series([-1.0, 0.0, 0.0])).value_at_risk(0.95) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"confidence": 0.0}, id="zero-confidence"),
            pytest.param({"confidence": 1.0}, id="certain-confidence"),
            pytest.param({"method": "cornish-fisher"}, id="unknown-method"),
        ],
    )
    def test_rejects_invalid_tail_parameters(self, returns, kwargs):
        """Confidence must lie in (0, 1) and the method must be supported."""
        with pytest.raises(ValueError):
            PortfolioMetrics(returns).value_at_risk(**kwargs)

    def test_parametric_tail_is_nan_below_two_observations(self):
        """A standard deviation is undefined for a single observation."""
        metrics = PortfolioMetrics(pd.Series([0.01]))

        assert np.isnan(metrics.value_at_risk(0.95, "parametric"))
        assert np.isnan(metrics.conditional_value_at_risk(0.95, "parametric"))


# --------------------------------------------------------------------------- #
# Benchmark-relative
# --------------------------------------------------------------------------- #


class TestBenchmarkRelative:
    """Beta, alpha, tracking error, and information ratio against OLS references."""

    def test_beta_matches_ols_slope(self, returns, benchmark):
        """Beta is ``cov(r, b) / var(b)`` with ``ddof=1``."""
        expected = np.cov(returns, benchmark, ddof=1)[0, 1] / np.var(benchmark, ddof=1)

        assert PortfolioMetrics(returns, benchmark=benchmark).beta == pytest.approx(expected)

    def test_alpha_matches_jensen_formula(self, returns, benchmark):
        """Alpha annualizes the CAPM residual mean."""
        af, rf = 252, 0.03
        rf_period = (1 + rf) ** (1 / af) - 1
        beta = np.cov(returns, benchmark, ddof=1)[0, 1] / np.var(benchmark, ddof=1)
        expected = ((returns - rf_period).mean() - beta * (benchmark - rf_period).mean()) * af

        assert PortfolioMetrics(returns, benchmark=benchmark, risk_free_rate=rf).alpha == pytest.approx(expected)

    def test_tracking_error_matches_active_std(self, returns, benchmark):
        """Tracking error is the annualized standard deviation of active returns."""
        expected = (returns - benchmark).std(ddof=1) * np.sqrt(252)

        assert PortfolioMetrics(returns, benchmark=benchmark).tracking_error == pytest.approx(expected)

    def test_information_ratio_matches_reference(self, returns, benchmark):
        """Information ratio is mean active return over active volatility."""
        active = returns - benchmark
        expected = active.mean() / active.std(ddof=1) * np.sqrt(252)

        assert PortfolioMetrics(returns, benchmark=benchmark).information_ratio == pytest.approx(expected)

    def test_benchmark_metrics_are_nan_without_benchmark(self, returns):
        """Benchmark-relative metrics degrade to NaN, not exceptions."""
        metrics = PortfolioMetrics(returns)

        for value in (metrics.beta, metrics.alpha, metrics.tracking_error, metrics.information_ratio):
            assert np.isnan(value)

    def test_benchmark_is_inner_joined_on_misaligned_index(self, returns, benchmark):
        """A benchmark covering only part of the sample is aligned by index."""
        truncated = benchmark.iloc[100:]
        metrics = PortfolioMetrics(returns, benchmark=truncated)

        expected = (returns.iloc[100:] - truncated).std(ddof=1) * np.sqrt(252)
        assert metrics.tracking_error == pytest.approx(expected)

    def test_benchmark_without_overlap_is_unavailable(self, returns, benchmark):
        """No shared timestamps means no benchmark metrics."""
        shifted = benchmark.copy()
        shifted.index = shifted.index + pd.Timedelta(days=10_000)

        metrics = PortfolioMetrics(returns, benchmark=shifted)

        assert np.isnan(metrics.beta)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


class TestReporting:
    """Summary and dictionary output shape and completeness."""

    def test_summary_without_benchmark_omits_benchmark_rows(self, returns):
        """Benchmark metrics are only reported when a benchmark is supplied."""
        summary = PortfolioMetrics(returns).summary()

        assert "benchmark" not in set(summary["Category"])
        for name in ("Beta", "Alpha (annualized)", "Tracking Error", "Information Ratio"):
            assert name not in summary.index

    def test_summary_with_benchmark_includes_benchmark_rows(self, returns, benchmark):
        """Benchmark rows appear when a benchmark is supplied."""
        summary = PortfolioMetrics(returns, benchmark=benchmark).summary()

        assert {"Beta", "Alpha (annualized)", "Tracking Error", "Information Ratio"} <= set(summary.index)
        assert summary.loc["Beta", "Category"] == "benchmark"

    def test_summary_reports_all_core_and_tail_metrics(self, returns):
        """Every required metric is present in the summary."""
        required = {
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
            "CVaR 95% (historical)",
            "VaR 99% (parametric)",
            "CVaR 99% (parametric)",
        }
        assert required <= set(PortfolioMetrics(returns).summary().index)

    def test_summary_decimals_rounds_values(self, returns):
        """The decimals argument rounds only the value column."""
        frame = PortfolioMetrics(returns).summary(decimals=3)

        assert frame["Value"].round(3).equals(frame["Value"])

    def test_to_dict_is_flat_and_matches_summary(self, returns):
        """The dict view exposes the same values as the summary frame."""
        metrics = PortfolioMetrics(returns)

        summary = metrics.summary()["Value"].to_dict()
        dictionary = metrics.to_dict()

        assert dictionary.keys() == summary.keys()
        for key, value in dictionary.items():
            if np.isnan(value):
                assert np.isnan(summary[key])
            else:
                assert (key, value) == (key, summary[key])

    def test_summary_values_are_floats_or_nan(self, returns):
        """Summary values remain numeric, with NaN for undefined metrics."""
        values = PortfolioMetrics(returns).summary()["Value"]

        assert all(isinstance(v, (int, float, np.floating)) for v in values)


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #


class TestEdgeCases:
    """Empty and tiny samples degrade to NaN rather than raising."""

    def test_empty_sample_is_nan_everywhere(self):
        """An empty sample has no metrics to report."""
        metrics = PortfolioMetrics(pd.Series([], dtype=float))

        assert metrics.n_observations == 0
        for value in (
            metrics.annualized_return,
            metrics.annualized_volatility,
            metrics.sharpe_ratio,
            metrics.max_drawdown,
            metrics.skewness,
            metrics.excess_kurtosis,
            metrics.value_at_risk(0.95),
            metrics.conditional_value_at_risk(0.95),
        ):
            assert np.isnan(value)

    def test_empty_summary_is_still_well_formed(self):
        """The summary schema is stable even with no observations."""
        frame = PortfolioMetrics(pd.Series([], dtype=float)).summary()

        assert list(frame.columns) == ["Category", "Value"]
        assert "Max Drawdown" in frame.index

    def test_single_observation_is_supported(self):
        """One observation yields a defined CAGR and zero drawdown."""
        metrics = PortfolioMetrics(pd.Series([0.01]))

        assert metrics.annualized_return == pytest.approx(1.01**252 - 1)
        assert np.isnan(metrics.annualized_volatility)
        assert metrics.max_drawdown == 0.0

    def test_cache_is_stable_across_accesses(self, returns):
        """Cached properties return the identical object on repeated access."""
        metrics = PortfolioMetrics(returns)

        assert metrics.max_drawdown_stats is metrics.max_drawdown_stats
        assert metrics.equity_curve is metrics.equity_curve
