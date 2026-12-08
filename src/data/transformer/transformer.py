"""Normalize daily price indexes, extract prices, and handle missing observations."""

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

import pandas as pd

LOGGER = logging.getLogger(__name__)

class Transformer(Protocol):
    """Define the DataFrame transformation interface and shared dispatch implementation.

    Attributes:
        name: Identifier for the transformation.
        fetcher_name: Compatible data provider, or ``"generic"`` for provider-independent steps.

    Example:
        >>> normalizer = DateTimeNormalizer()
        >>> normalizer.name
        'datetime_normalizer'
    """

    def __init__(self, name: str, fetcher_name: str):
        """Store the transformation identifier and compatible provider name."""
        self.name = name
        self.fetcher_name = fetcher_name

    def _method(self, data: pd.DataFrame) -> pd.DataFrame:
        """Implement a DataFrame transformation in a concrete transformer."""
        ...

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the concrete transformation to a DataFrame.

        Args:
            data: Input frame expected by the concrete transformer.

        Returns:
            The transformed frame. Validation and errors depend on the concrete step.
        """
        return self._method(data)


class DateTimeNormalizer(Transformer):
    """Convert datetime-like row labels to local calendar dates at midnight.

    Missing dates are dropped; row order and duplicate dates are preserved.
    Invalid datetime strings raise an error rather than being silently discarded.

    Example:
        >>> normalizer = DateTimeNormalizer()
    """
    def __init__(self):
        """
        Initialize the DateTimeNormalizer.

        The transformer converts the row index into a timezone-naive
        ``DatetimeIndex`` at midnight, named ``"Date"``. Rows whose index value
        cannot be represented as a date (``NaT``) are dropped.

        Examples
        --------
        normalizer = DateTimeNormalizer()
        clean = normalizer.transform(raw_prices)
        """
        super().__init__("datetime_normalizer", "generic")

    def _method(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize the index of the given DataFrame to timezone-naive midnight timestamps.

        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame to normalize. Its index must be datetime-like or convertible to datetime
            (e.g., ISO-formatted strings). Timezone-aware timestamps keep their local wall-clock
            date; the timezone information is discarded.

        Returns
        -------
        pd.DataFrame
            A DataFrame with a timezone-naive, midnight-normalized ``DatetimeIndex`` named ``"Date"``.
            The input DataFrame is never modified, and its row order is preserved.

        Raises
        ------
        TypeError
            If the index is a ``MultiIndex``.
        ValueError
            If the index values cannot be parsed as datetimes.
        """
        if isinstance(data.index, pd.MultiIndex):
            raise TypeError("DateTimeNormalizer does not support a MultiIndex.")

        idx = data.index
        if not isinstance(idx, pd.DatetimeIndex):
            idx = pd.DatetimeIndex(pd.to_datetime(idx))
        if idx.tz is not None:
            idx = idx.tz_localize(None)

        idx = idx.normalize().rename("Date")
        out = data.set_axis(idx, axis=0)

        # NaT has no calendar date, so those rows cannot be aligned with the rest of the data.
        if idx.hasnans:
            out = out.loc[idx.notna()]
        return out


class IndexDeduplicator(Transformer):
    """Stably sort index labels and retain one row per distinct label.

    Attributes:
        keep: Whether to retain the first or last occurrence in original row order.

    Example:
        >>> deduplicator = IndexDeduplicator(keep="last")
    """
    def __init__(self, keep: Literal["first", "last"] = "last"):
        """
        Initialize the IndexDeduplicator.

        Parameters
        ----------
        keep : {"first", "last"}, default="last"
            Which occurrence to retain when an index label appears more than once.
            Occurrences are ranked by their original row order.

        Examples
        --------
        deduplicator = IndexDeduplicator(keep="last")
        unique = deduplicator.transform(prices)
        """
        if keep not in ("first", "last"):
            raise ValueError("keep must be 'first' or 'last'")
        super().__init__("index_deduplicator", "generic")
        self.keep = keep

    def _method(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Sort the DataFrame chronologically and remove duplicated index labels.

        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame to clean.

        Returns
        -------
        pd.DataFrame
            A DataFrame sorted by index with unique index labels.
        """
        out = data.sort_index(kind="stable")
        return out[~out.index.duplicated(keep=self.keep)]


class AdjCloseExtractor(Transformer):
    """Select adjusted close prices with elementwise regular-close fallback.

    Both price fields must exist in the named Price column level. A missing field
    raises KeyError; fallback applies to missing cells, not missing price fields.

    Example:
        >>> extractor = AdjCloseExtractor()
    """
    def __init__(self):
        """
        Initialize the AdjCloseExtractor.

        This transformer extracts the adjusted close prices from a DataFrame containing historical market data.
        If adjusted close prices are not available, it falls back to the regular close prices.
        Ideally to be used from data extracted from Yahoo Finance (yfinance library).

        """
        super().__init__("adj_close_extractor", "yahoo_finance")

    def _method(self, data: pd.DataFrame) -> pd.DataFrame | None:
        """
        Extract adjusted close prices, replacing missing cells with regular close prices.

        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame containing historical market data with a multi-level column index where the first level is the price type (e.g., "Adj Close", "Close") and the second level is the ticker symbol.

        Returns
        -------
        pd.DataFrame
            Prices indexed like the input, with one column per ticker. Cells missing in both
            price fields remain missing.

        Raises
        ------
        KeyError
            If either price field or the named ``Price`` column level is absent.
        ValueError
            If both extracted price frames are empty.
        """

        adj = data.xs("Adj Close", axis=1, level="Price")
        close = data.xs("Close", axis=1, level="Price")
        
        if adj.empty and close.empty:
            raise ValueError("No valid price data available")
        
        return adj.where(adj.notna(), close)


class MissingValuesAllows(Transformer):
    """Drop columns whose missing-value fraction exceeds a threshold.

    Attributes:
        max_pct: Inclusive maximum fraction of missing rows tolerated per column.

    Example:
        >>> transformer = MissingValuesAllows(max_pct=0.2)
    """
    def __init__(self, max_pct: float = 0.1):
        """
        Initialize the MissingValuesAllows transformer.

        Parameters
        ----------
        max_pct : float
            The maximum allowed proportion of missing values for each column (ticker). Columns with a higher proportion of missing values will be removed.

        Raises
        ------
        ValueError
            If max_pct is not between 0 and 1.
        """
        if not 0 <= max_pct <= 1:
            raise ValueError("max_pct must be between 0 and 1")
        super().__init__("missing_values_allows", "generic")
        self.max_pct = max_pct

    def _method(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Remove columns (tickers) from the DataFrame that have a proportion of missing values exceeding the allowed maximum.

        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame containing historical market data with tickers as columns.

        Returns
        -------
        pd.DataFrame
            A DataFrame with columns having missing values within the allowed threshold.
            Rows, retained values, and column order are preserved; no gaps are filled.

        Raises
        ------
        ValueError
            If no columns qualify, including when the input has no rows.
        """

        nan_pct = data.isna().mean()

        valid_tickers = nan_pct[
            nan_pct <= self.max_pct
        ].index

        removed_tickers = nan_pct[
            nan_pct > self.max_pct
        ].index.tolist()

        if removed_tickers:
            LOGGER.warning(
                "Removing %d tickers with > %.0f%% NaNs: %s",
                len(removed_tickers),
                self.max_pct * 100,
                removed_tickers,
            )
        if valid_tickers.empty:
            raise ValueError("No valid tickers remaining after removing columns with excessive missing values")

        return data.loc[:, valid_tickers]

class FillMissingValues(Transformer):
    """Propagate observed values forward or backward within each column.

    Attributes:
        method: Direction of propagation: "ffill" or "bfill".
        limit: Maximum consecutive missing values filled, or None for no limit.

    Example:
        >>> transformer = FillMissingValues(limit=1)
    """
    def __init__(self, method: Literal["ffill", "bfill"] = "ffill", limit: int = None):

        """
        Initialize the FillMissingValues transformer.

        Parameters
        ----------
        method : str, optional
            The method to use for filling missing values. Must be one of 'ffill' or 'bfill'. Default is 'ffill'.
        limit : int, optional
            The maximum number of consecutive NaNs to fill when using 'ffill' or 'bfill'. Default is None (no limit).

        Raises
        ------
        ValueError
            If the specified method is not 'ffill' or 'bfill'. The limit is checked by pandas
            when the transformation runs and must be a positive integer or None.
        """
        if method not in ("ffill", "bfill"):
            raise ValueError("method must be one of 'ffill' or 'bfill'")
        super().__init__("fill_missing_values", "generic")
        self.method = method
        self.limit = limit

    def _method(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing values in the DataFrame using the specified method.

        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame containing historical market data with tickers as columns.

        Returns
        -------
        pd.DataFrame
            A DataFrame with missing values filled according to the specified method.
        """

        if self.method == "ffill":
            return data.ffill(limit=self.limit)
        else:
            return data.bfill(limit=self.limit)
