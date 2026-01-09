"""Streamlit dashboard for monitoring regimes and model comparison."""
from __future__ import annotations
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from data_sources.market_data import download_ohlcv
from data_sources.vix_data import download_vix
from data_sources.fashion_proxy import download_fashion_proxy
from features import make_regressors
from models.prophet_regressor import ProphetRegressor
from models.sarimax_regressor import SARIMAXRegressor
from regime import risk_regime, trend_regime, anomaly_flag
from config import cfg


st.set_page_config(layout="wide", page_title="Volatility-Aware Regime Monitor")


def main():
    st.sidebar.title("Monitor Settings")
    ticker = st.sidebar.text_input("Target ticker", value="AAPL")
    start = st.sidebar.date_input("Start date", value=datetime(2018, 1, 1))
    end = st.sidebar.date_input("End date", value=datetime.today())
    split = st.sidebar.date_input("Split date (train/test)", value=datetime(2023, 1, 1))
    use_vix = st.sidebar.checkbox("Use VIX", value=True)
    fashion_choice = st.sidebar.text_input("Fashion tickers (comma)", value=",".join(cfg.default_fashion_candidates))
    model_choice = st.sidebar.selectbox("Model", ["Prophet Baseline", "Prophet+Regressors", "SARIMAX"])

    st.title("Volatility-Aware Equity Regime Monitoring")

    # Data load
    try:
        price = download_ohlcv(ticker, str(start), str(end))
    except Exception as e:
        st.error(f"Could not load price data: {e}")
        return

    vix = download_vix(str(start), str(end)) if use_vix else pd.DataFrame()
    fashion = download_fashion_proxy([t.strip() for t in fashion_choice.split(",")], str(start), str(end))
    regs = make_regressors(price, vix, fashion)

    # Simple plot: price
    st.header("Regime Overview")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(price.index, price["Adj Close"], label=ticker)
    ax.set_title(f"{ticker} Price")
    ax.legend()
    st.pyplot(fig)

    # Model selection and forecast on last N days
    st.header("Model Comparison")
    split_dt = pd.to_datetime(split)
    df = pd.DataFrame({"ds": price.index, "y": price["Adj Close"].values})
    merged = df.set_index("ds").join(regs).reset_index().dropna()
    train = merged[merged["ds"] < split_dt]
    test = merged[merged["ds"] >= split_dt]

    if model_choice == "Prophet Baseline":
        model = ProphetRegressor()
        model.fit(train[["ds", "y"]])
        pred = model.predict(pd.concat([train[["ds","y"]], test[["ds"]]], ignore_index=True).tail(len(test)))
    elif model_choice == "Prophet+Regressors":
        exog_cols = regs.columns.tolist()
        model = ProphetRegressor(regressors=exog_cols)
        model.fit(train[["ds", "y"] + exog_cols])
        pred = model.predict(pd.concat([train[["ds","y"] + exog_cols], test[["ds"] + exog_cols]], ignore_index=True).tail(len(test)))
    else:
        try:
            sar = SARIMAXRegressor()
            endog = train.set_index("ds")["y"]
            exog_train = train.set_index("ds")[regs.columns.tolist()]
            exog_test = test.set_index("ds")[regs.columns.tolist()]
            sar.fit(endog, exog=exog_train)
            pred = sar.predict(0, len(test) - 1, exog=exog_test)
            pred = pred.reset_index(drop=True)
            pred["ds"] = test["ds"].reset_index(drop=True)
        except Exception as e:
            st.error(f"SARIMAX failed: {e}")
            return

    st.subheader("Forecast vs Actual")
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(test["ds"], test["y"], label="Actual")
    ax2.plot(pred["ds"], pred.get("yhat", pred.get("yhat", None)), label="Forecast")
    if "yhat_lower" in pred.columns and "yhat_upper" in pred.columns:
        ax2.fill_between(pred["ds"], pred["yhat_lower"], pred["yhat_upper"], color="gray", alpha=0.2)
    ax2.set_title("Forecast vs Actual (test)")
    ax2.legend()
    st.pyplot(fig2)

    st.header("Feature Diagnostics")
    st.write(regs.tail())


if __name__ == "__main__":
    main()
