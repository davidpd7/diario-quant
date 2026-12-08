"""Tests for fetcher."""

import pandas as pd
import pytest

from data.fetcher import fetcher as fetcher_module
from data.fetcher.fetcher import YahooFinanceFetcher


def _download_frame(tickers: list[str], dates: list[str]) -> pd.DataFrame:
    """Build a yfinance-style multi-level DataFrame (Price x Ticker) filled with ones."""
    columns = pd.MultiIndex.from_product([["Adj Close", "Close"], tickers], names=["Price", "Ticker"])
    return pd.DataFrame(1.0, index=pd.to_datetime(dates), columns=columns)


@pytest.fixture
def downloads(monkeypatch):
    """Replace yfinance.download and time.sleep; yields the list of recorded calls."""
    calls: list[dict] = []
    sleeps: list[float] = []
    state = {"responder": lambda tickers, attempt: _download_frame(list(tickers), ["2024-01-02"])}

    def fake_download(tickers, **kwargs):
        """Record the call and return (or raise) whatever the configured responder produces."""
        calls.append({"tickers": list(tickers), **kwargs})
        attempt = sum(1 for c in calls if c["tickers"] == list(tickers))
        result = state["responder"](tickers, attempt)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(fetcher_module.yf, "download", fake_download)
    monkeypatch.setattr(fetcher_module.time, "sleep", sleeps.append)
    return type("Downloads", (), {"calls": calls, "sleeps": sleeps, "state": state})


def test_fetch_returns_downloaded_data(downloads):
    """Fetch returns downloaded data."""
    result = YahooFinanceFetcher(["AAA", "BBB"], "2024-01-01", "2024-02-01").fetch()

    assert sorted(result.columns.get_level_values("Ticker").unique()) == ["AAA", "BBB"]
    assert downloads.calls[0]["start"] == "2024-01-01"
    assert downloads.calls[0]["end"] == "2024-02-01"
    assert downloads.calls[0]["auto_adjust"] is False


def test_tickers_are_downloaded_in_batches(downloads):
    """Tickers are downloaded in batches."""
    tickers = [f"T{i}" for i in range(5)]

    YahooFinanceFetcher(tickers, "2024-01-01", "2024-02-01")._fetch(batch_size=2)

    assert [c["tickers"] for c in downloads.calls] == [["T0", "T1"], ["T2", "T3"], ["T4"]]


def test_batches_are_concatenated_and_sorted_by_date(downloads):
    """Batches are concatenated and sorted by date."""
    dates = {"A": ["2024-01-03"], "B": ["2024-01-02"]}
    downloads.state["responder"] = lambda tickers, attempt: _download_frame(list(tickers), dates[tickers[0]])

    result = YahooFinanceFetcher(["A", "B"], "2024-01-01", "2024-02-01")._fetch(batch_size=1)

    assert result.index.is_monotonic_increasing
    assert len(result) == 2


def test_retries_with_increasing_pause_until_success(downloads):
    """Retries with increasing pause until success."""
    def responder(tickers, attempt):
        """Fail on the first two attempts, then return valid data."""
        if attempt < 3:
            return RuntimeError("temporary failure")
        return _download_frame(list(tickers), ["2024-01-02"])

    downloads.state["responder"] = responder

    result = YahooFinanceFetcher(["A"], "2024-01-01", "2024-02-01")._fetch(retries=3, pause=1.5)

    assert not result.empty
    assert len(downloads.calls) == 3
    assert downloads.sleeps == [1.5, 3.0]


def test_empty_response_is_retried(downloads):
    """Empty response is retried."""
    downloads.state["responder"] = lambda tickers, attempt: (
        pd.DataFrame() if attempt == 1 else _download_frame(list(tickers), ["2024-01-02"])
    )

    result = YahooFinanceFetcher(["A"], "2024-01-01", "2024-02-01")._fetch(retries=2)

    assert not result.empty
    assert len(downloads.calls) == 2


def test_failed_batch_is_skipped_when_another_succeeds(downloads):
    """Failed batch is skipped when another succeeds."""
    downloads.state["responder"] = lambda tickers, attempt: (
        RuntimeError("down") if tickers[0] == "BAD" else _download_frame(list(tickers), ["2024-01-02"])
    )

    result = YahooFinanceFetcher(["BAD", "GOOD"], "2024-01-01", "2024-02-01")._fetch(retries=1, batch_size=1)

    assert list(result.columns.get_level_values("Ticker").unique()) == ["GOOD"]


def test_raises_when_every_batch_fails(downloads):
    """Raises when every batch fails."""
    downloads.state["responder"] = lambda tickers, attempt: RuntimeError("down")

    with pytest.raises(RuntimeError, match="Download failed for all tickers"):
        YahooFinanceFetcher(["A"], "2024-01-01", "2024-02-01")._fetch(retries=2)

    assert len(downloads.calls) == 2


@pytest.mark.parametrize(
    "tickers, kwargs, message",
    [
        ([], {}, "No tickers"),
        (["A"], {"retries": 0}, "retries"),
        (["A"], {"batch_size": 0}, "batch_size"),
    ],
)
def test_invalid_arguments_are_rejected_before_downloading(downloads, tickers, kwargs, message):
    """Invalid arguments are rejected before downloading."""
    with pytest.raises(ValueError, match=message):
        YahooFinanceFetcher(tickers, "2024-01-01", "2024-02-01")._fetch(**kwargs)

    assert downloads.calls == []
