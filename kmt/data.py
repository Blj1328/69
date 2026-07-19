"""Binance public kline fetcher with fallback to data-api.binance.vision."""
from __future__ import annotations

import time
import requests
import pandas as pd
import numpy as np


_BINANCE_PRIMARY = "https://api.binance.com"
_BINANCE_FALLBACK = "https://data-api.binance.vision"


def _fetch_klines_once(host: str, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000):
    url = f"{host}/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": limit,
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch all klines in [start_ms, end_ms] with pagination."""
    frames = []
    cur = start_ms
    hosts = [_BINANCE_PRIMARY, _BINANCE_FALLBACK]
    host_idx = 0
    while cur < end_ms:
        rows = None
        last_err = None
        for attempt in range(len(hosts)):
            host = hosts[(host_idx + attempt) % len(hosts)]
            try:
                rows = _fetch_klines_once(host, symbol, interval, cur, end_ms)
                host_idx = (host_idx + attempt) % len(hosts)  # stick with working host
                break
            except Exception as e:
                last_err = e
                time.sleep(0.4)
        if rows is None:
            raise RuntimeError(f"fetch failed {symbol} {interval}: {last_err}")
        if not rows:
            break
        df = pd.DataFrame(rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ])
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = df[c].astype(float)
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df = df.set_index("dt")
        frames.append(df)
        last_close = int(df["close_time"].iloc[-1])
        if last_close <= cur:
            break
        cur = last_close + 1
        if len(rows) < 1000:
            break
        time.sleep(0.1)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


class DataFetcher:
    """Tiny facade that caches nothing but exposes fetch_klines via a class."""

    @staticmethod
    def get(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        return fetch_klines(symbol, interval, start_ms, end_ms)


def interval_to_ms(interval: str) -> int:
    """Convert '4h' / '1d' / '15m' to milliseconds."""
    unit = interval[-1]
    n = int(interval[:-1])
    if unit == "m":
        return n * 60_000
    if unit == "h":
        return n * 3_600_000
    if unit == "d":
        return n * 86_400_000
    if unit == "w":
        return n * 604_800_000
    raise ValueError(f"unknown interval {interval}")
