"""Binance public data fetcher.

Uses the public endpoint data-api.binance.vision as a fallback / primary
(no API key required, just historical klines).
"""
import time
import requests
import pandas as pd
import numpy as np


BINANCE_PRIMARY = "https://api.binance.com"
BINANCE_FALLBACK = "https://data-api.binance.vision"


def _fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int,
                  base_url: str) -> list:
    url = f"{base_url}/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": 1000,
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_klines(symbol: str, interval: str,
                 start_time: str, end_time: str,
                 base_urls=(BINANCE_PRIMARY, BINANCE_FALLBACK)) -> pd.DataFrame:
    """Fetch historical klines between two ISO dates. Returns DataFrame with
    open_time, open, high, low, close, volume, close_time columns.
    """
    start_ms = int(pd.Timestamp(start_time).timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_time).timestamp() * 1000)

    all_rows = []
    cur_start = start_ms
    base_url = base_urls[0]
    last_error = None

    while cur_start < end_ms:
        # Try each base URL
        rows = None
        for url in base_urls:
            try:
                rows = _fetch_klines(symbol, interval, cur_start, end_ms, url)
                if rows:
                    base_url = url  # stick with the one that worked
                break
            except Exception as e:
                last_error = e
                continue
        if rows is None:
            raise RuntimeError(f"All Binance endpoints failed: {last_error}")
        if not rows:
            break
        all_rows.extend(rows)
        last_close_time = rows[-1][6]
        if last_close_time <= cur_start:
            break
        cur_start = last_close_time + 1
        time.sleep(0.05)  # be polite

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.drop_duplicates(subset=["open_time"]).set_index("open_time")
    df = df[["open", "high", "low", "close", "volume", "close_time"]]
    return df


class DataFetcher:
    """Convenience class for fetching klines."""

    def __init__(self, base_urls=(BINANCE_PRIMARY, BINANCE_FALLBACK)):
        self.base_urls = base_urls

    def get(self, symbol: str, interval: str,
            start_time: str, end_time: str) -> pd.DataFrame:
        return fetch_klines(symbol, interval, start_time, end_time, self.base_urls)

    def resample_to(self, df: pd.DataFrame, interval: str) -> pd.DataFrame:
        """Resample a 1m/1h frame to a higher interval using close_time."""
        df = df.copy()
        df["open_time"] = df.index
        out = df.resample(interval, label="left", closed="left").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "close_time": "last",
            "open_time": "first",
        }).dropna(subset=["open"])
        out.index.name = "open_time"
        return out
