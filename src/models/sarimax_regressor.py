"""SARIMAX wrapper using statsmodels for exogenous regression and intervals."""
from __future__ import annotations
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from typing import Optional


class SARIMAXRegressor:
    def __init__(self, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0)) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.model_fit = None

    def fit(self, endog: pd.Series, exog: Optional[pd.DataFrame] = None) -> None:
        mod = SARIMAX(endog, exog=exog, order=self.order, seasonal_order=self.seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
        self.model_fit = mod.fit(disp=False)

    def predict(self, start: int, end: int, exog: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if self.model_fit is None:
            raise RuntimeError("Model not fitted")
        pred = self.model_fit.get_forecast(steps=(end - start + 1), exog=exog)
        mean = pred.predicted_mean
        ci = pred.conf_int()
        out = pd.DataFrame({"yhat": mean, "yhat_lower": ci.iloc[:, 0], "yhat_upper": ci.iloc[:, 1]})
        return out
