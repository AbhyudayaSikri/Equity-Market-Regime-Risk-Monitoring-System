"""Backtesting and evaluation CLI for baseline vs enhanced models."""
from __future__ import annotations
import argparse
import os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from math import sqrt
from typing import Dict

from data_sources.market_data import download_ohlcv
from data_sources.vix_data import download_vix
from data_sources.fashion_proxy import download_fashion_proxy
from data_sources.capitol_trades import load_capitol_csv, load_capitol_from_url
from features import make_regressors
from models.prophet_regressor import ProphetRegressor
from models.sarimax_regressor import SARIMAXRegressor
from regime import risk_regime, trend_regime, anomaly_flag
from config import cfg


def evaluate_forecast(actual: pd.Series, pred_mean: pd.Series, lower: pd.Series, upper: pd.Series) -> Dict[str, float]:
    errors = actual - pred_mean
    mae = mean_absolute_error(actual, pred_mean)
    rmse = sqrt(mean_squared_error(actual, pred_mean))
    mape = (np.mean(np.abs(errors / actual.replace(0, np.nan))) * 100)
    coverage = ((actual >= lower) & (actual <= upper)).mean() * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "Coverage": coverage}


def save_metrics(outpath: str, metrics: Dict[str, Dict[str, float]]) -> None:
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    df = pd.DataFrame(metrics)
    df.to_csv(outpath)


def run_backtest(ticker: str, start: str, end: str, split: str, fashion_candidates=None, capitol_path: str | None = None) -> None:
    price = download_ohlcv(ticker, start, end)
    vix = download_vix(start, end)
    if fashion_candidates is None:
        fashion_candidates = cfg.default_fashion_candidates
    fashion = download_fashion_proxy(fashion_candidates, start, end)
    capitol = None
    if capitol_path:
        if capitol_path.startswith("http"):
            capitol = load_capitol_from_url(capitol_path)
        else:
            capitol = load_capitol_csv(capitol_path)

    regs = make_regressors(price, vix, fashion, capitol)

    # Prepare prophet frames
    df = pd.DataFrame({"ds": price.index, "y": price["Adj Close"].values})
    merged = df.set_index("ds").join(regs).reset_index()
    merged = merged.dropna()

    split_date = pd.to_datetime(split)
    train = merged[merged["ds"] < split_date]
    test = merged[merged["ds"] >= split_date]

    results = {}

    # Baseline Prophet
    base = ProphetRegressor(regressors=None)
    base.fit(train[["ds", "y"]])
    future = test[["ds"]].copy()
    future = pd.concat([future, test[[]]], axis=1)
    base_pred = base.predict(pd.concat([train[["ds","y"]], future], ignore_index=True).tail(len(test)).assign(**{}))
    # Prophet returns index-aligned ds
    bp = base_pred.loc[base_pred["ds"].isin(test["ds"])].reset_index(drop=True)
    results["baseline"] = evaluate_forecast(test["y"].reset_index(drop=True), bp["yhat"], bp["yhat_lower"], bp["yhat_upper"])

    # Enhanced Prophet with regressors
    exog_cols = regs.columns.tolist()
    enh = ProphetRegressor(regressors=exog_cols)
    enh_train = train[["ds", "y"] + exog_cols]
    enh.fit(enh_train)
    enh_future = test[["ds"] + exog_cols]
    enh_pred = enh.predict(pd.concat([enh_train, enh_future], ignore_index=True).tail(len(test)))
    ep = enh_pred.loc[enh_pred["ds"].isin(test["ds"])].reset_index(drop=True)
    results["enhanced"] = evaluate_forecast(test["y"].reset_index(drop=True), ep["yhat"], ep["yhat_lower"], ep["yhat_upper"])

    # Optional SARIMAX
    sar_res = {}
    try:
        sar = SARIMAXRegressor()
        endog = train.set_index("ds")["y"]
        exog_train = train.set_index("ds")[exog_cols]
        exog_test = test.set_index("ds")[exog_cols]
        sar.fit(endog, exog=exog_train)
        sf = sar.predict(0, len(test) - 1, exog=exog_test)
        sar_res = evaluate_forecast(test["y"].reset_index(drop=True), sf["yhat"].values, sf["yhat_lower"].values, sf["yhat_upper"].values)
        results["sarimax"] = sar_res
    except Exception:
        results["sarimax"] = {"error": "sarimax failed"}

    # Save metrics
    os.makedirs(cfg.reports_dir, exist_ok=True)
    save_metrics(os.path.join(cfg.reports_dir, "metrics.csv"), results)
    print("Backtest complete. Metrics saved to reports/metrics.csv")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--capitol", required=False)
    args = parser.parse_args()
    run_backtest(args.ticker, args.start, args.end, args.split, capitol_path=args.capitol)


if __name__ == "__main__":
    cli()
