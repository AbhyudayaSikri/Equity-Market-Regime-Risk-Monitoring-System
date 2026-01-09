"""Regime definitions and risk flags based on VIX and realized volatility."""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Tuple


def risk_regime(vix: pd.Series, realized_vol: pd.Series) -> pd.Series:
    """Return Low/Med/High risk regime based on joint quantiles of VIX and realized vol."""
    combined = (vix.rank(pct=True) + realized_vol.rank(pct=True)) / 2.0
    bins = pd.qcut(combined, q=3, labels=["Low", "Medium", "High"])
    return bins


def trend_regime(trend_series: pd.Series, window: int = 5) -> pd.Series:
    slope = trend_series.diff().rolling(window).mean()
    return pd.Series(np.where(slope > 0, "Up", "Down"), index=trend_series.index)


def anomaly_flag(actual: pd.Series, lower: pd.Series, upper: pd.Series, errors: pd.Series, k: float = 3.0) -> pd.Series:
    out = pd.Series(index=actual.index, dtype=object)
    outside = (~actual.between(lower, upper))
    thr = errors.rolling(20).std() * k
    large_error = (errors.abs() > thr)
    out[outside & large_error] = "Anomaly"
    out[~outside & large_error] = "LargeError"
    out[~outside & ~large_error] = "None"
    out = out.fillna("None")
    return out
