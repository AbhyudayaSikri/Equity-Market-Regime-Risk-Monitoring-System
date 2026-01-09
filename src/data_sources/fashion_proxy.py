"""Fetch fashion / consumer discretionary proxy tickers."""
from __future__ import annotations
import pandas as pd
import yfinance as yf
from typing import List


def download_fashion_proxy(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """Download and return adjusted close prices for the given tickers, merged to a single DF.

    Returns DataFrame with Adj Close columns for each ticker and Date index.
    """
    out = {}
    for t in tickers:
        try:
            df = yf.download(t, start=start, end=end, progress=False)
            if df.empty:
                continue
            out[t] = df["Adj Close"].rename(t)
        except Exception:
            continue
    if not out:
        raise ValueError("No fashion proxy data available for provided tickers")
    merged = pd.concat(out.values(), axis=1)
    merged.index = pd.to_datetime(merged.index)
    return merged
