"""Market data helpers: download OHLCV from yfinance."""
from __future__ import annotations
import pandas as pd
import yfinance as yf
from typing import Optional


def download_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV for ticker and return DataFrame with date index.

    Args:
        ticker: ticker symbol recognizable by yfinance.
        start: ISO date start.
        end: ISO date end.

    Returns:
        DataFrame indexed by date with columns: Open, High, Low, Close, Adj Close, Volume
    """
    data = yf.download(ticker, start=start, end=end, progress=False)
    if data.empty:
        raise ValueError(f"No data for ticker {ticker} in range {start} to {end}")
    data.index = pd.to_datetime(data.index)
    return data
