"""Tests for metrics."""

import numpy as np
import pandas as pd
import pytest

from metrics.metrics import LogReturn


@pytest.fixture
def log_return() -> LogReturn:
    """Provide a default LogReturn metric."""
    return LogReturn()


class TestLogReturnNumpy:
    """Tests for LogReturn applied to NumPy arrays."""

    def test_matches_known_values(self, log_return):
        """Matches known values."""
        result = log_return.compute(np.array([1.0, 2.0, 4.0, 8.0]))

        np.testing.assert_allclose(result, np.log(2.0) * np.ones(3))

    def test_output_is_one_row_shorter(self, log_return):
        """Output is one row shorter."""
        assert log_return.compute(np.array([1.0, 2.0, 3.0])).shape == (2,)

    def test_two_dimensional_input_diffs_along_rows(self, log_return):
        """Two dimensional input diffs along rows."""
        data = np.array([[1.0, 2.0], [2.0, 8.0], [4.0, 8.0]])

        result = log_return.compute(data)

        np.testing.assert_allclose(result, [[np.log(2), np.log(4)], [np.log(2), 0.0]])

    def test_single_observation_gives_empty_result(self, log_return):
        """Single observation gives empty result."""
        assert log_return.compute(np.array([5.0])).size == 0


class TestLogReturnPandas:
    """Tests for LogReturn applied to pandas Series and DataFrames."""

    def test_series_has_leading_nan_and_known_values(self, log_return):
        """Series has leading NaN and known values."""
        result = log_return.compute(pd.Series([1.0, 2.0, 4.0]))

        assert np.isnan(result.iloc[0])
        np.testing.assert_allclose(result.iloc[1:], np.log(2.0))

    def test_series_keeps_index_and_length(self, log_return):
        """Series keeps index and length."""
        data = pd.Series([1.0, 2.0, 4.0], index=pd.date_range("2024-01-01", periods=3))

        result = log_return.compute(data)

        pd.testing.assert_index_equal(result.index, data.index)

    def test_dataframe_is_computed_per_column(self, log_return):
        """DataFrame is computed per column."""
        data = pd.DataFrame({"A": [1.0, 2.0, 4.0], "B": [4.0, 2.0, 1.0]})

        result = log_return.compute(data)

        pd.testing.assert_frame_equal(
            result, pd.DataFrame({"A": [np.nan, np.log(2), np.log(2)], "B": [np.nan, -np.log(2), -np.log(2)]})
        )

    def test_missing_values_propagate_to_adjacent_returns(self, log_return):
        """Missing values propagate to adjacent returns."""
        result = log_return.compute(pd.Series([1.0, np.nan, 4.0, 8.0]))

        assert result.isna().tolist() == [True, True, True, False]

    def test_does_not_mutate_input(self, log_return):
        """Does not mutate input."""
        data = pd.DataFrame({"A": [1.0, 2.0, 4.0]})
        snapshot = data.copy()

        log_return.compute(data)

        pd.testing.assert_frame_equal(data, snapshot)

    def test_zero_price_yields_infinite_return(self, log_return):
        """Zero price yields infinite return."""
        with np.errstate(divide="ignore"):
            result = log_return.compute(pd.Series([1.0, 0.0]))

        assert result.iloc[1] == -np.inf


class TestLogReturnMetadata:
    """Tests for the name and representation of LogReturn."""

    def test_default_name(self, log_return):
        """Default name."""
        assert log_return.name == "log_return"

    def test_custom_name_and_repr(self):
        """Custom name and repr."""
        metric = LogReturn(name="r")

        assert metric.name == "r"
        assert repr(metric) == "LogReturn(name='r')"
