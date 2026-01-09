"""Ingest public flow tables either from CSV or a user-provided URL.

Expected CSV columns: date, ticker, transaction_type (BUY/SELL), amount_range (string or numeric)
"""
from __future__ import annotations
from typing import Optional
import pandas as pd
import requests


def load_capitol_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_capitol_from_url(url: str) -> pd.DataFrame:
    # Try read_html; may raise ValueError if no tables
    try:
        tables = pd.read_html(url)
    except Exception as e:
        raise ValueError(f"Could not read tables from url: {e}")
    # Pick the largest table by rows
    tables.sort(key=lambda t: len(t), reverse=True)
    df = tables[0]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df
