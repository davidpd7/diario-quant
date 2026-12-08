"""Download Yahoo Finance price histories in batches with bounded retries."""

import logging
from typing import Protocol, Sequence, Dict
import time

import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataFetcher(Protocol):
    """Define a fetch interface that delegates to a provider-specific implementation.

    Example:
        >>> fetcher = YahooFinanceFetcher(["AAPL"], "2024-01-01", "2024-02-01")
    """
    def __init__(self):
        """Initialize the provider-specific fetcher interface."""
        ...
    def _fetch(self) -> pd.Series | pd.DataFrame:
        """Supply provider-specific retrieval in a concrete fetcher."""
        ...
    def fetch(self) -> pd.Series | pd.DataFrame:
        """Fetch data using the provider-specific implementation.

        Returns:
            Price data returned by the underlying provider.

        Raises:
            ValueError: If the provider rejects its configuration.
            RuntimeError: If the provider cannot retrieve any data.
        """
        return self._fetch()

class YahooFinanceFetcher(DataFetcher):
    """Download raw Yahoo Finance prices, retaining successful batches.

    Failed batches are retried and then skipped. Fetching raises RuntimeError if
    no batch succeeds; a successful response does not guarantee every ticker exists.

    Attributes:
        tickers: Symbols requested from Yahoo Finance.
        start: Inclusive start date passed to yfinance.
        end: Exclusive end date passed to yfinance.

    Example:
        >>> fetcher = YahooFinanceFetcher(["AAPL"], "2024-01-01", "2024-02-01")
    """
    def __init__(self, tickers: Sequence[str], start: str, end: str):

        """
        Initialize the YahooFinanceFetcher with the given tickers and date range.

        Parameters
        ----------
        tickers : Sequence[str]
            A sequence of ticker symbols to fetch data for.
        start : str
            The start date for fetching historical data in the format 'YYYY-MM-DD'.
        end : str
            The exclusive end date for fetching historical data in the format 'YYYY-MM-DD'.


        Examples
        --------
        tickers = [
            "^GSPC",
            "^DJI",
            "^IXIC",
            "^NDX",
            "^RUT",
            "^VIX",
            "^FTSE",
            "^GDAXI",
            "^FCHI",
            "^N225",
            "^HSI",
            "^STOXX50E"
        ]
        start = "2023-01-01"
        end = "2023-12-31"

        fetcher = YahooFinanceFetcher(
            tickers=list(tickers ),
            start=start,
            end=end
        )
        
        """
        
    
        self.tickers = tickers
        self.start = start
        self.end = end

    def _fetch(
        self,
        retries: int = 3,
        pause: float = 2.0,
        batch_size: int = 20,
        threads: bool | int = 4,
    ) -> pd.DataFrame:

        """
        Fetch historical market data for the specified tickers within the given date range.

        Parameters
        ----------
        retries : int, default=3
            The number of times to retry fetching data in case of failure.
        pause : float, default=2.0
            Base delay in seconds; the actual delay is pause multiplied by the attempt number.
        batch_size : int, default=20
            The number of tickers to fetch in each batch.
        threads : bool | int, default=4
            The number of threads to use for downloading data. If False, single-threaded download is used.

        Returns
        -------
        pd.DataFrame
            Successful batches concatenated column-wise and sorted by date. Failed batches
            are skipped, so some requested tickers may be absent.

        Raises
        ------
        ValueError
            If tickers is empty, retries is less than one, or batch_size is less than one.
        RuntimeError
            If every batch fails or returns an empty response.
        """

        if not self.tickers:
            raise ValueError("No tickers provided")

        if retries < 1:
            raise ValueError("retries must be >= 1")

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        results = []

        for i in range(0, len(self.tickers), batch_size):

            batch = self.tickers[i:i + batch_size]
            last_error = None
            raw = pd.DataFrame()

            for attempt in range(1, retries + 1):

                try:
                    raw = yf.download(
                        tickers=batch,
                        start=self.start,
                        end=self.end,
                        auto_adjust=False,
                        actions=False,
                        progress=False,
                        threads=threads,
                        group_by="column",
                        timeout=30,
                        multi_level_index=True,
                    )

                    if isinstance(raw, pd.DataFrame) and not raw.empty:
                        break

                    last_error = RuntimeError("Empty Yahoo Finance response")

                except Exception as exc:
                    last_error = exc

                if attempt < retries:
                    delay = pause * attempt
                    logger.warning(
                        "Download failed for %s. Retry %d/%d in %.1fs: %s",
                        batch, attempt, retries, delay, last_error
                    )
                    time.sleep(delay)

            else:
                logger.error(
                    "Failed downloading batch %s: %s",
                    batch, last_error
                )
                continue

            results.append(raw)

        if not results:
            raise RuntimeError(
                f"Download failed for all tickers: {self.tickers}"
            )

        data = pd.concat(results, axis=1)

        return data.sort_index()
