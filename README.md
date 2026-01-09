# Volatility-Aware Equity Regime Monitoring with External Indicators

Educational monitoring tool for equity regimes and forecast calibration. It produces monitoring signals: regime labels, risk flags, and forecast uncertainty, and evaluates whether external indicators (VIX, fashion proxy, and public flows) improve forecasting and interval calibration.

Features
- Download OHLCV for target equities and exogenous indicators (VIX, fashion proxy tickers, optional public "capitol" flows CSV or URL).
- Feature engineering: returns, realized volatility, drawdowns, rolling stats, lagged features.
- Models: Prophet baseline (no regressors), Prophet with regressors, optional SARIMAX with exogenous regressors.
- Backtesting with split/rolling options, metrics (MAE, RMSE, MAPE), and interval coverage.
- Regime detection (Low/Med/High risk by VIX & realized vol), trend regime, anomaly flags.
- Streamlit dashboard for monitoring and diagnostics.

Quickstart

1. Create a virtual environment (Python 3.12+ recommended) and install:

```powershell
python -m pip install -r requirements.txt
```

2. Run a backtest (example):

```powershell
python -m src.backtest --ticker AAPL --start 2018-01-01 --end 2024-12-31 --split 2023-01-01
```

3. Run the dashboard:

```powershell
streamlit run src/dashboard.py
```

Disclaimer

Educational purposes only.  Language used: "risk flag", "watchlist", "monitoring hold", "elevated volatility regime".

Resume bullets

- Volatility-aware monitoring system that fuses realized volatility and VIX to label risk regimes and raise calibrated risk flags.
- Integrates exogenous indicators (VIX, consumer/fashion proxies, and public flow tables) to improve forecast accuracy and interval calibration.
- Emphasizes interval calibration and backtested evaluation (MAE/RMSE/MAPE + coverage) rather than alpha claims.
