"""Prophet model wrapper supporting regressors and interval forecasts."""
from __future__ import annotations
import pandas as pd
from prophet import Prophet
from typing import Iterable, Optional


class ProphetRegressor:
    def __init__(self, regressors: Optional[Iterable[str]] = None) -> None:
        self.regressors = list(regressors) if regressors is not None else []
        self.model: Prophet | None = None

    def fit(self, df: pd.DataFrame) -> None:
        """Fit Prophet on a frame with columns ds, y, and optional regressors."""
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        for r in self.regressors:
            m.add_regressor(r)
        m.fit(df)
        self.model = m

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        """Return forecast with yhat, yhat_lower, yhat_upper."""
        if self.model is None:
            raise RuntimeError("Model not fitted")
        return self.model.predict(future)
