"""Data fetcher: Binance public klines.

Primary endpoint: https://api.binance.com
Fallback:         https://data-api.binance.vision
"""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests


BASE_URLS = ["https://api.binance.com", "https://data-api.binance.vision"]


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000) -> pd.DataFrame:
    """Fetch Binance klines between [start_ms, end_ms] (UTC ms)."""
    frames = []
    cur = start_ms
    for base in BASE_URLS:
        url = f"{base}/api/v3/klines"
        while cur < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cur,
                "endTime": end_ms,
                "limit": limit,
            }
            try:
                r = requests.get(url, params=params, timeout=20)
                if r.status_code != 200:
                    break
                data = r.json()
                if not data:
                    break
                frames.extend(data)
                last_open = data[-1][0]
                if last_open <= cur:
                    break
                cur = last_open + 1
                time.sleep(0.05)
            except Exception:
                break
        if frames:
            break
    if not frames:
        return pd.DataFrame()
    df = pd.DataFrame(
        frames,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "n_trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    df.drop_duplicates(subset=["open_time"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


class DataFetcher:
    """Convenience wrapper."""
    def fetch(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        return fetch_klines(symbol, interval, start_ms, end_ms)

    def fetch_range(self, symbol: str, interval: str, start: str, end: str) -> pd.DataFrame:
        """start/end like '2024-01-01'."""
        s = pd.Timestamp(start, tz="UTC")
        e = pd.Timestamp(end, tz="UTC")
        return fetch_klines(symbol, interval, int(s.timestamp() * 1000), int(e.timestamp() * 1000))
