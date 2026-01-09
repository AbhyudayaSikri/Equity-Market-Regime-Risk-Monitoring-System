"""Feature engineering utilities: returns, realized vol, drawdown, lags, rolling stats."""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List, Dict


def compute_returns(df: pd.DataFrame, price_col: str = "Adj Close") -> pd.Series:
    return df[price_col].pct_change()


def realized_vol(returns: pd.Series, window: int = 20) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(252)


def rolling_drawdown(df: pd.DataFrame, price_col: str = "Adj Close", window: int = 252) -> pd.Series:
    roll_max = df[price_col].rolling(window, min_periods=1).max()
    drawdown = df[price_col] / roll_max - 1.0
    return drawdown


def make_regressors(
    price_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    fashion_df: pd.DataFrame,
    capitol_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of daily regressors aligned by date.

    Columns: vix_level, vix_change_1d, vix_5d_mean, fashion_return_5d, fashion_vol_20d, capitol_net_flow_7d
    """
    df = pd.DataFrame(index=price_df.index)
    price = price_df["Adj Close"].ffill()
    ret = price.pct_change()

    # VIX
    v = vix_df.reindex(df.index).ffill()
    df["vix_level"] = v["vix_close"]
    df["vix_change_1d"] = df["vix_level"].pct_change()
    df["vix_5d_mean"] = df["vix_level"].rolling(5).mean()

    # Fashion proxy: take first column as proxy if multiple
    if not fashion_df.empty:
        fashion = fashion_df.reindex(df.index).ffill()
        proxy = fashion.iloc[:, 0]
        df["fashion_return_5d"] = proxy.pct_change().rolling(5).sum()
        df["fashion_vol_20d"] = proxy.pct_change().rolling(20).std() * np.sqrt(252)
    else:
        df["fashion_return_5d"] = np.nan
        df["fashion_vol_20d"] = np.nan

    # Capitol flows: expect a DataFrame with columns date, ticker, transaction_type
    if capitol_df is not None and not capitol_df.empty:
        cap = capitol_df.copy()
        cap["date"] = pd.to_datetime(cap["date"]).dt.normalize()
        cap = cap.set_index("date")
        # convert BUY/SELL to +1/-1
        cap["sign"] = cap["transaction_type"].str.upper().map({"BUY": 1, "SELL": -1}).fillna(0)
        flow = cap["sign"].resample("D").sum()
        df["capitol_net_flow_7d"] = flow.reindex(df.index).fillna(0).rolling(7).sum()
    else:
        df["capitol_net_flow_7d"] = 0

    # add realized vol and drawdown
    df["realized_vol_20d"] = ret.rolling(20).std() * np.sqrt(252)
    df["drawdown_252d"] = rolling_drawdown(price_df)

    # align and fill
    df = df.ffill().dropna()
    return df
