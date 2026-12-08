"""Define tabular report interfaces and per-column missing-data summaries."""

from typing import Protocol

import pandas as pd
from plotly import data


class Report(Protocol):
    """Describe a titled report with an optional source DataFrame.

    Attributes:
        title: Human-readable report title.

    Example:
        See MissingDataReport for a concrete report accepting a DataFrame.
    """

    def __init__(self, title: str) -> None:
        """Store report metadata without computing a summary.

        Args:
            title: Human-readable report title.
        """
        self.title = title

    def run(self, data: pd.DataFrame | None = None) -> pd.DataFrame:
        """
        Declare the tabular reporting hook; implementations supply the summary.

        Args:
            data: Optional source DataFrame. Concrete implementations may require it.

        Returns:
            DataFrame containing the report summary.

        """
        ...


class MissingDataReport(Report):
    """Summarize coverage and missing values for each input column.

    Attributes:
        title: Fixed title, 'missing data report'.

    Example:
        >>> data = pd.DataFrame({'price': [1.0, None]})
        >>> MissingDataReport().run(data).loc['price', 'Missing (%)']
        np.float64(50.0)
    """

    def __init__(self) -> None:
        """Store the source frame and the missing-data report title."""
        super().__init__('missing data report')

    def run(self, data: pd.DataFrame | None = None) -> pd.DataFrame:
        """Build a per-column summary sorted by descending missing percentage.

        Observations counts non-null entries; Missing counts null entries;
        Missing (%) is the null fraction multiplied by 100. First Valid and
        Last Valid contain index labels in row order, not chronological extrema.
        All-null columns have no valid index labels. The source is not modified.

        Returns:
            DataFrame indexed by source column names with Observations, Missing,
            Missing (%), First Valid, and Last Valid columns. With zero input
            rows, missing percentages are NaN.

        Example:
            >>> data = pd.DataFrame({'complete': [1, 2], 'partial': [None, 3]})
            >>> MissingDataReport().run(data).index.tolist()
            ['partial', 'complete']
        """
        report = pd.DataFrame({
            "Observations": data.notna().sum(),
            "Missing": data.isna().sum(),
            "Missing (%)": data.isna().mean() * 100,
            "First Valid": data.apply(lambda s: s.first_valid_index()),
            "Last Valid": data.apply(lambda s: s.last_valid_index()),
        })
        return report.sort_values("Missing (%)", ascending=False)