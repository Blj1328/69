"""Binance public-API data fetcher with mirror fallback."""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests

PRIMARY = "https://api.binance.com"
FALLBACK = "https://data-api.binance.vision"

INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 900_000 * 2, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
    "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
    "1w": 604_800_000,
}


class DataFetcher:
    def __init__(self, base: Optional[str] = None, timeout: float = 30.0):
        self.base = base or PRIMARY
        self.fallback = FALLBACK
        self.timeout = timeout

    def _get(self, path: str, params: dict) -> dict:
        last_err = None
        for host in (self.base, self.fallback):
            url = host + path
            try:
                r = requests.get(url, params=params, timeout=self.timeout)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last_err = e
                time.sleep(0.5)
        raise RuntimeError(f"all hosts failed: {last_err}")

    def fetch_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        step = 1000 * INTERVAL_MS[interval]
        out = []
        cur = start_ms
        while cur < end_ms:
            params = {
                "symbol": symbol, "interval": interval,
                "startTime": cur, "endTime": end_ms, "limit": 1000,
            }
            data = self._get("/api/v3/klines", params)
            if not data:
                break
            out.extend(data)
            last_open = data[-1][0]
            if last_open <= cur:
                break
            cur = last_open + INTERVAL_MS[interval]
            if len(data) < 1000:
                break
            time.sleep(0.05)
        if not out:
            return pd.DataFrame()
        df = pd.DataFrame(out, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ])
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
        for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[c] = pd.to_numeric(df[c])
        df["close_time"] = pd.to_numeric(df["close_time"])
        df = df.drop_duplicates(subset=["open_time"]).set_index("open_time").sort_index()
        return df[["open", "high", "low", "close", "volume", "close_time"]]


def fetch(symbol: str, interval: str, start: str, end: str, fetcher: Optional[DataFetcher] = None) -> pd.DataFrame:
    f = fetcher or DataFetcher()
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC")
    return f.fetch_klines(symbol, interval, int(s.timestamp() * 1000), int(e.timestamp() * 1000))
