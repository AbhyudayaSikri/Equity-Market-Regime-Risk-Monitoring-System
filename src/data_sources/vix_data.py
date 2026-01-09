"""Fetch VIX data via yfinance."""
from __future__ import annotations
import pandas as pd
import yfinance as yf


def download_vix(start: str, end: str) -> pd.DataFrame:
    vix = yf.download("^VIX", start=start, end=end, progress=False)
    if vix.empty:
        raise ValueError("VIX download returned no data")
    vix.index = pd.to_datetime(vix.index)
    return vix[["Close"]].rename(columns={"Close": "vix_close"})
