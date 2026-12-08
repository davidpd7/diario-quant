"""Tests for the tabular report interfaces and the missing-data summary."""

import numpy as np
import pandas as pd
import pytest

from reports.report import MissingDataReport, Report


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """A frame with a partially missing column and a fully missing column."""
    return pd.DataFrame(
        {
            "price": [1.0, None, 3.0],
            "volume": [None, None, None],
            "open": [1.0, 2.0, 3.0],
        }
    )


class TestMissingDataReportMetadata:
    """Titles and retained source handling."""

    def test_sets_the_fixed_report_title(self, sample_frame):
        """The report advertises a stable, human-readable title."""
        assert MissingDataReport(sample_frame).title == "missing data report"

    def test_retains_source_frame_by_reference(self, sample_frame):
        """The source is kept, not copied, so later edits are visible."""
        report = MissingDataReport(sample_frame)

        assert report.data is sample_frame

    def test_satisfies_the_report_protocol_shape(self, sample_frame):
        """The concrete report exposes the title, data, and run members of Report."""
        report = MissingDataReport(sample_frame)

        assert hasattr(report, "title")
        assert hasattr(report, "data")
        assert callable(report.run)
        assert isinstance(report.run(), pd.DataFrame)

    def test_title_can_be_set_through_the_protocol(self, sample_frame):
        """A Report implementation accepts a custom title and optional data."""
        report = Report("custom", sample_frame)

        assert (report.title, report.data) == ("custom", sample_frame)
        assert report.data is sample_frame

    def test_report_protocol_defaults_data_to_none(self):
        """The protocol leaves data unset when no frame is supplied."""
        assert Report("custom").data is None


class TestMissingDataReportSummary:
    """Per-column coverage and missing-value statistics."""

    def test_reports_one_row_per_column(self, sample_frame):
        """Every source column gets exactly one summary row."""
        assert MissingDataReport(sample_frame).run().index.tolist() == [
            "volume",
            "price",
            "open",
        ]

    def test_counts_observations_and_missing_values(self, sample_frame):
        """Observations counts non-null entries; Missing counts null entries."""
        result = MissingDataReport(sample_frame).run()

        assert result.loc["price", "Observations"] == 2
        assert result.loc["price", "Missing"] == 1
        assert result.loc["volume", "Observations"] == 0
        assert result.loc["volume", "Missing"] == 3
        assert result.loc["open", "Missing"] == 0

    def test_computes_missing_percentage(self, sample_frame):
        """Missing (%) is the null fraction scaled to 0-100."""
        result = MissingDataReport(sample_frame).run()

        assert result.loc["price", "Missing (%)"] == pytest.approx(100 / 3)
        assert result.loc["volume", "Missing (%)"] == 100.0
        assert result.loc["open", "Missing (%)"] == 0.0

    def test_rows_are_sorted_by_descending_missing_percentage(self, sample_frame):
        """The worst-covered column is reported first."""
        percentages = MissingDataReport(sample_frame).run()["Missing (%)"].tolist()

        assert percentages == sorted(percentages, reverse=True)

    def test_first_and_last_valid_are_positional_labels(self):
        """First/Last Valid are the first and last non-null index labels in row order."""
        data = pd.DataFrame({"price": [None, 2.0, None, 4.0, None]})

        result = MissingDataReport(data).run()

        assert result.loc["price", "First Valid"] == 1
        assert result.loc["price", "Last Valid"] == 3

    def test_all_null_column_has_no_valid_labels(self, sample_frame):
        """A fully missing column reports NaN for both valid-label bounds."""
        result = MissingDataReport(sample_frame).run()

        assert np.isnan(result.loc["volume", "First Valid"])
        assert np.isnan(result.loc["volume", "Last Valid"])

    def test_valid_label_columns_take_the_index_dtype(self):
        """Datetime sources keep datetime First/Last Valid rather than numeric labels."""
        index = pd.date_range("2024-01-01", periods=3, name="dt")
        data = pd.DataFrame({"price": [1.0, None, 3.0]}, index=index)

        result = MissingDataReport(data).run()

        assert result.loc["price", "First Valid"] == pd.Timestamp("2024-01-01")
        assert result.loc["price", "Last Valid"] == pd.Timestamp("2024-01-03")
        assert pd.api.types.is_datetime64_any_dtype(result["First Valid"])

    def test_empty_frame_yields_nan_percentages(self):
        """With zero rows the missing fraction is undefined, reported as NaN."""
        result = MissingDataReport(pd.DataFrame({"a": pd.Series(dtype="float64")})).run()

        assert result.loc["a", "Observations"] == 0
        assert result.loc["a", "Missing"] == 0
        assert np.isnan(result.loc["a", "Missing (%)"])

    def test_zero_row_zero_column_frame_is_empty(self):
        """A frame without columns produces an empty summary."""
        result = MissingDataReport(pd.DataFrame()).run()

        assert result.empty

    def test_complete_columns_preserve_source_order(self):
        """Columns without missing values report zero and keep source order."""
        data = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})

        result = MissingDataReport(data).run()

        assert result.index.tolist() == ["a", "b", "c"]
        assert result["Missing"].tolist() == [0, 0, 0]
        assert result["Missing (%)"].tolist() == [0.0, 0.0, 0.0]

    def test_summary_dtypes(self, sample_frame):
        """Counts are integers while percentages and labels are floats."""
        result = MissingDataReport(sample_frame).run()

        assert result["Observations"].dtype == np.int64
        assert result["Missing"].dtype == np.int64
        assert pd.api.types.is_float_dtype(result["Missing (%)"])

    def test_does_not_mutate_source(self, sample_frame):
        """Reporting is read-only on the caller's frame."""
        snapshot = sample_frame.copy()

        MissingDataReport(sample_frame).run()

        pd.testing.assert_frame_equal(sample_frame, snapshot)
