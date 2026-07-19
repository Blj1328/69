"""Binance public kline fetcher with data-api.binance.vision fallback."""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests


class DataFetcher:
    PRIMARY = "https://api.binance.com"
    FALLBACK = "https://data-api.binance.vision"

    def __init__(self, timeout: float = 20.0, retry: int = 3):
        self.timeout = timeout
        self.retry = retry

    def _get(self, path: str, params: dict) -> dict:
        last_err = None
        for host in (self.PRIMARY, self.FALLBACK):
            url = host + path
            for attempt in range(self.retry):
                try:
                    r = requests.get(url, params=params, timeout=self.timeout)
                    if r.status_code == 200:
                        return r.json()
                    if r.status_code == 429 or r.status_code >= 500:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    last_err = f"{r.status_code} {r.text[:200]}"
                    break
                except Exception as e:  # network error
                    last_err = str(e)
                    time.sleep(0.3 * (attempt + 1))
        raise RuntimeError(f"fetch failed {path} params={params}: {last_err}")

    def klines(self, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000) -> pd.DataFrame:
        """Fetch klines between [start_ms, end_ms] inclusive; paginate."""
        rows = []
        cur = start_ms
        while cur < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cur,
                "endTime": end_ms,
                "limit": limit,
            }
            data = self._get("/api/v3/klines", params)
            if not data:
                break
            rows.extend(data)
            last_close = int(data[-1][6])  # close_time
            if last_close <= cur:
                # no progress; nudge
                cur = last_close + 1
            else:
                cur = last_close + 1
            if len(data) < limit:
                break
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "n_trades",
            "taker_buy_base", "taker_buy_quote", "ignore"
        ])
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = df["close_time"].astype("int64")
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        df = df.set_index("open_time").sort_index()
        # drop partial last bar if its close_time > end_ms
        df = df[df["close_time"] <= end_ms]
        return df[["open", "high", "low", "close", "volume", "close_time"]]


INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
}
