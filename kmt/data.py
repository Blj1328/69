"""Data fetcher for Binance klines with primary + fallback URLs.

Uses the public Binance API (api.binance.com) with data-api.binance.vision as
fallback (no API key required for klines endpoint).
"""
import os
import time
import pickle
from typing import Optional, List
import requests
import pandas as pd


class DataFetcher:
    BASE_URLS = [
        "https://api.binance.com",
        "https://data-api.binance.vision",
    ]
    CACHE_DIR = "/workspace/.cache"

    def __init__(self, base_urls: Optional[List[str]] = None, cache_dir: Optional[str] = None):
        if base_urls:
            self.BASE_URLS = base_urls
        if cache_dir:
            self.CACHE_DIR = cache_dir
        os.makedirs(self.CACHE_DIR, exist_ok=True)

    def _cache_path(self, symbol: str, interval: str, start: str, end: str) -> str:
        return os.path.join(self.CACHE_DIR, f"{symbol}_{interval}_{start}_{end}.pkl")

    def fetch_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000) -> list:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": limit,
        }
        last_err = None
        for url in self.BASE_URLS:
            try:
                r = requests.get(f"{url}/api/v3/klines", params=params, timeout=30)
                if r.status_code == 200:
                    return r.json()
                last_err = f"{url} -> HTTP {r.status_code}"
            except Exception as e:
                last_err = f"{url} -> {e}"
                continue
        raise RuntimeError(f"Failed to fetch {symbol} {interval}: {last_err}")

    def fetch_range(self, symbol: str, interval: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
        """Fetch klines between [start, end) for the given symbol/interval, paginating as needed.
        start/end are date strings like '2023-07-01'.
        Returns DataFrame with columns: open_time, open, high, low, close, volume, close_time
        """
        if use_cache:
            cp = self._cache_path(symbol, interval, start, end)
            if os.path.exists(cp):
                with open(cp, "rb") as f:
                    return pickle.load(f)

        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end, tz="UTC")
        start_ms = int(start_ts.timestamp() * 1000)
        end_ms = int(end_ts.timestamp() * 1000)
        all_rows = []
        cur = start_ms
        while cur < end_ms:
            data = self.fetch_klines(symbol, interval, cur, end_ms, limit=1000)
            if not data:
                break
            all_rows.extend(data)
            last_open = data[-1][0]
            if last_open <= cur:
                break
            cur = last_open + 1
            if len(data) < 1000:
                break
            time.sleep(0.15)  # be polite

        if not all_rows:
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])

        df = pd.DataFrame(all_rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ])
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        # Drop duplicates by open_time
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        df = df[["open_time", "open", "high", "low", "close", "volume", "close_time"]]

        if use_cache:
            with open(self._cache_path(symbol, interval, start, end), "wb") as f:
                pickle.dump(df, f)
        return df
