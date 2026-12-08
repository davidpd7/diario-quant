"""Tests for transformer."""

import pandas as pd
import pytest

from data.transformer.transformer import (
    AdjCloseExtractor,
    DateTimeNormalizer,
    FillMissingValues,
    IndexDeduplicator,
    MissingValuesAllows,
)


def _price_frame(adj: dict[str, list], close: dict[str, list]) -> pd.DataFrame:
    """Build a yfinance-style multi-level DataFrame from adjusted and regular close prices per ticker."""
    columns = {("Adj Close", t): v for t, v in adj.items()}
    columns.update({("Close", t): v for t, v in close.items()})
    data = pd.DataFrame(columns)
    data.columns = pd.MultiIndex.from_tuples(data.columns, names=["Price", "Ticker"])
    return data


class TestAdjCloseExtractor:
    """Tests for AdjCloseExtractor, which selects adjusted close prices with a close-price fallback."""

    def test_returns_adjusted_close_per_ticker(self):
        """Returns adjusted close per ticker."""
        data = _price_frame(
            adj={"AAPL": [150, 152, 154], "MSFT": [300, 305, 310]},
            close={"AAPL": [149, 151, 153], "MSFT": [299, 304, 309]},
        )

        result = AdjCloseExtractor().transform(data)

        assert list(result.columns) == ["AAPL", "MSFT"]
        assert result["AAPL"].tolist() == [150, 152, 154]
        assert result["MSFT"].tolist() == [300, 305, 310]

    def test_falls_back_to_close_where_adjusted_is_missing(self):
        """Falls back to close where adjusted is missing."""
        data = _price_frame(
            adj={"AAPL": [150.0, None, 154.0]},
            close={"AAPL": [149.0, 151.0, 153.0]},
        )

        result = AdjCloseExtractor().transform(data)

        assert result["AAPL"].tolist() == [150.0, 151.0, 154.0]

    def test_keeps_nan_when_both_prices_are_missing(self):
        """Keeps NaN when both prices are missing."""
        data = _price_frame(adj={"AAPL": [None, 1.0]}, close={"AAPL": [None, 1.0]})

        result = AdjCloseExtractor().transform(data)

        assert pd.isna(result["AAPL"].iloc[0])

    def test_raises_when_there_is_no_price_data(self):
        """Raises when there is no price data."""
        data = _price_frame(adj={"AAPL": []}, close={"AAPL": []})

        with pytest.raises(ValueError, match="No valid price data"):
            AdjCloseExtractor().transform(data)

    def test_does_not_mutate_input(self):
        """Does not mutate input."""
        data = _price_frame(adj={"AAPL": [1.0, None]}, close={"AAPL": [1.0, 2.0]})
        snapshot = data.copy()

        AdjCloseExtractor().transform(data)

        pd.testing.assert_frame_equal(data, snapshot)


class TestDateTimeNormalizer:
    """Tests for DateTimeNormalizer, which produces a timezone-naive midnight DatetimeIndex."""

    def test_exposes_name_and_fetcher_name(self):
        """Exposes name and fetcher name."""
        normalizer = DateTimeNormalizer()

        assert normalizer.name == "datetime_normalizer"
        assert normalizer.fetcher_name == "generic"

    def test_truncates_intraday_timestamps_and_names_index(self):
        """Truncates intraday timestamps and names index."""
        data = pd.DataFrame(
            {"a": [1, 2]}, index=pd.to_datetime(["2024-01-02 15:30", "2024-01-03 09:00"])
        )

        result = DateTimeNormalizer().transform(data)

        assert result.index.name == "Date"
        assert list(result.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]

    def test_strips_timezone_keeping_local_calendar_date(self):
        """Strips timezone keeping local calendar date."""
        index = pd.to_datetime(["2024-01-02 23:30"]).tz_localize("America/New_York")
        data = pd.DataFrame({"a": [1]}, index=index)

        result = DateTimeNormalizer().transform(data)

        assert result.index.tz is None
        assert result.index[0] == pd.Timestamp("2024-01-02")

    def test_converts_iso_string_index(self):
        """Converts ISO string index."""
        data = pd.DataFrame({"a": [1, 2]}, index=["2024-01-02", "2024-01-03"])

        result = DateTimeNormalizer().transform(data)

        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.index[0] == pd.Timestamp("2024-01-02")

    def test_drops_rows_with_missing_dates(self):
        """Drops rows with missing dates."""
        data = pd.DataFrame({"a": [1, 2, 3]}, index=["2024-01-02", None, "2024-01-04"])

        result = DateTimeNormalizer().transform(data)

        assert result["a"].tolist() == [1, 3]
        assert not result.index.hasnans

    def test_preserves_row_order_and_values(self):
        """Preserves row order and values."""
        data = pd.DataFrame(
            {"a": [3, 1, 2]}, index=pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"])
        )

        result = DateTimeNormalizer().transform(data)

        assert result["a"].tolist() == [3, 1, 2]

    def test_does_not_mutate_input(self):
        """Does not mutate input."""
        data = pd.DataFrame({"a": [1]}, index=pd.to_datetime(["2024-01-02 10:00"]))
        snapshot = data.copy()

        DateTimeNormalizer().transform(data)

        pd.testing.assert_frame_equal(data, snapshot)

    def test_handles_empty_frame(self):
        """Handles empty frame."""
        data = pd.DataFrame({"a": []}, index=pd.DatetimeIndex([]))

        result = DateTimeNormalizer().transform(data)

        assert result.empty
        assert result.index.name == "Date"

    def test_rejects_multiindex(self):
        """Rejects MultiIndex."""
        data = pd.DataFrame({"a": [1]}, index=pd.MultiIndex.from_tuples([(1, 2)]))

        with pytest.raises(TypeError, match="MultiIndex"):
            DateTimeNormalizer().transform(data)

    def test_rejects_unparseable_index(self):
        """Rejects unparseable index."""
        data = pd.DataFrame({"a": [1]}, index=["not a date"])

        with pytest.raises(ValueError):
            DateTimeNormalizer().transform(data)


class TestIndexDeduplicator:
    """Tests for IndexDeduplicator, which sorts by index and removes duplicate labels."""

    @pytest.fixture
    def duplicated(self) -> pd.DataFrame:
        """Provide an unsorted frame in which 2024-01-02 appears twice."""
        return pd.DataFrame(
            {"a": [1, 2, 3, 4]},
            index=pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-02", "2024-01-03"]),
        )

    @pytest.mark.parametrize("keep, expected", [("last", 3), ("first", 1)])
    def test_keeps_requested_occurrence_in_original_order(self, duplicated, keep, expected):
        """Keeps requested occurrence in original order."""
        result = IndexDeduplicator(keep=keep).transform(duplicated)

        assert result.loc["2024-01-02", "a"] == expected

    def test_defaults_to_keeping_last(self, duplicated):
        """Defaults to keeping last."""
        assert IndexDeduplicator().keep == "last"

    def test_sorts_chronologically_with_unique_index(self, duplicated):
        """Sorts chronologically with unique index."""
        result = IndexDeduplicator().transform(duplicated)

        assert result.index.is_unique
        assert result.index.is_monotonic_increasing
        assert len(result) == 3

    def test_leaves_clean_frame_unchanged(self):
        """Leaves clean frame unchanged."""
        data = pd.DataFrame({"a": [1, 2]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        pd.testing.assert_frame_equal(IndexDeduplicator().transform(data), data)

    def test_does_not_mutate_input(self, duplicated):
        """Does not mutate input."""
        snapshot = duplicated.copy()

        IndexDeduplicator().transform(duplicated)

        pd.testing.assert_frame_equal(duplicated, snapshot)

    def test_rejects_invalid_keep(self):
        """Rejects invalid keep."""
        with pytest.raises(ValueError, match="keep"):
            IndexDeduplicator(keep="middle")


class TestMissingValuesAllows:
    """Tests for MissingValuesAllows, which drops columns with too many missing values."""

    @pytest.fixture
    def prices(self) -> pd.DataFrame:
        """Provide a frame with one complete, one slightly sparse and one mostly empty column."""
        return pd.DataFrame(
            {
                "full": [1.0, 2.0, 3.0, 4.0],
                "edge": [1.0, None, 3.0, 4.0],
                "sparse": [1.0, None, None, None],
            }
        )

    def test_exposes_name_and_fetcher_name(self):
        """Exposes name and fetcher name."""
        transformer = MissingValuesAllows()

        assert transformer.name == "missing_values_allows"
        assert transformer.fetcher_name == "generic"

    def test_default_threshold_is_ten_percent(self):
        """Default threshold is ten percent."""
        assert MissingValuesAllows().max_pct == 0.1

    def test_removes_columns_above_threshold(self, prices):
        """Removes columns above threshold."""
        result = MissingValuesAllows(max_pct=0.5).transform(prices)

        assert list(result.columns) == ["full", "edge"]

    def test_threshold_is_inclusive(self, prices):
        """Threshold is inclusive."""
        result = MissingValuesAllows(max_pct=0.25).transform(prices)

        assert "edge" in result.columns

    def test_keeps_rows_and_values_untouched(self, prices):
        """Keeps rows and values untouched."""
        result = MissingValuesAllows(max_pct=0.5).transform(prices)

        pd.testing.assert_frame_equal(result, prices[["full", "edge"]])

    def test_zero_threshold_keeps_only_complete_columns(self, prices):
        """Zero threshold keeps only complete columns."""
        assert list(MissingValuesAllows(max_pct=0).transform(prices).columns) == ["full"]

    def test_logs_removed_tickers(self, prices, caplog):
        """Logs removed tickers."""
        with caplog.at_level("WARNING"):
            MissingValuesAllows(max_pct=0.5).transform(prices)

        assert "sparse" in caplog.text

    def test_raises_when_no_column_remains(self):
        """Raises when no column remains."""
        data = pd.DataFrame({"a": [None, None], "b": [None, 1.0]})

        with pytest.raises(ValueError, match="No valid tickers"):
            MissingValuesAllows(max_pct=0.1).transform(data)

    def test_falsy_column_labels_are_handled(self):
        """Falsy column labels are handled."""
        data = pd.DataFrame({0: [1.0, 2.0]})

        assert list(MissingValuesAllows().transform(data).columns) == [0]

    def test_does_not_mutate_input(self, prices):
        """Does not mutate input."""
        snapshot = prices.copy()

        MissingValuesAllows(max_pct=0.5).transform(prices)

        pd.testing.assert_frame_equal(prices, snapshot)

    @pytest.mark.parametrize("max_pct", [-0.1, 1.1])
    def test_rejects_out_of_range_threshold(self, max_pct):
        """Rejects out of range threshold."""
        with pytest.raises(ValueError, match="between 0 and 1"):
            MissingValuesAllows(max_pct=max_pct)


class TestFillMissingValues:
    """Tests for FillMissingValues, which forward- or backward-fills gaps."""

    @pytest.fixture
    def gappy(self) -> pd.DataFrame:
        """Provide a frame with leading, interior and trailing gaps."""
        return pd.DataFrame({"a": [None, 1.0, None, None, 4.0], "b": [1.0, None, 3.0, None, None]})

    def test_exposes_name_and_fetcher_name(self):
        """Exposes name and fetcher name."""
        transformer = FillMissingValues()

        assert transformer.name == "fill_missing_values"
        assert transformer.fetcher_name == "generic"

    def test_forward_fill_is_the_default(self, gappy):
        """Forward fill is the default."""
        result = FillMissingValues().transform(gappy)

        assert result["a"].tolist()[1:] == [1.0, 1.0, 1.0, 4.0]
        assert pd.isna(result["a"].iloc[0])
        assert result["b"].tolist() == [1.0, 1.0, 3.0, 3.0, 3.0]

    def test_backward_fill(self, gappy):
        """Backward fill."""
        result = FillMissingValues(method="bfill").transform(gappy)

        assert result["a"].tolist() == [1.0, 1.0, 4.0, 4.0, 4.0]
        assert result["b"].tolist()[:3] == [1.0, 3.0, 3.0]
        assert pd.isna(result["b"].iloc[4])

    def test_limit_caps_consecutive_fills(self, gappy):
        """Limit caps consecutive fills."""
        result = FillMissingValues(limit=1).transform(gappy)

        assert result["a"].iloc[1] == 1.0
        assert result["a"].iloc[2] == 1.0
        assert pd.isna(result["a"].iloc[3])

    def test_limit_applies_to_backward_fill(self, gappy):
        """Limit applies to backward fill."""
        result = FillMissingValues(method="bfill", limit=1).transform(gappy)

        assert pd.isna(result["a"].iloc[2])
        assert result["a"].iloc[3] == 4.0

    def test_complete_frame_is_unchanged(self):
        """Complete frame is unchanged."""
        data = pd.DataFrame({"a": [1.0, 2.0]})

        pd.testing.assert_frame_equal(FillMissingValues().transform(data), data)

    def test_does_not_mutate_input(self, gappy):
        """Does not mutate input."""
        snapshot = gappy.copy()

        FillMissingValues().transform(gappy)

        pd.testing.assert_frame_equal(gappy, snapshot)

    def test_rejects_unknown_method(self):
        """Rejects unknown method."""
        with pytest.raises(ValueError, match="ffill"):
            FillMissingValues(method="mean")
