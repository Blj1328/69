"""Data fetching for KMT backtests.

Uses Binance public kline API. Primary host: api.binance.com.
Fallback host: data-api.binance.vision (public sample data, no auth).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
import requests


BINANCE_HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]


@dataclass
class DataFetcher:
    """Fetches historical klines from Binance public API."""
    timeout: int = 30
    max_retries: int = 3

    def _get(self, path: str, params: dict) -> dict | list:
        last_err = None
        for host in BINANCE_HOSTS:
            url = f"{host}{path}"
            for attempt in range(self.max_retries):
                try:
                    r = requests.get(url, params=params, timeout=self.timeout)
                    if r.status_code == 200:
                        return r.json()
                    last_err = f"{r.status_code} {r.text[:200]}"
                except Exception as e:
                    last_err = str(e)
                time.sleep(0.5)
        raise RuntimeError(f"All Binance hosts failed: {last_err}")

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        limit_per_call: int = 1000,
    ) -> pd.DataFrame:
        """Fetch klines for [start_ms, end_ms). Returns DataFrame with columns:
        open_time, open, high, low, close, volume, close_time.
        """
        all_rows: List[list] = []
        cur = start_ms
        while cur < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cur,
                "endTime": end_ms - 1,
                "limit": limit_per_call,
            }
            data = self._get("/api/v3/klines", params)
            if not data:
                break
            for row in data:
                all_rows.append([
                    int(row[0]),          # open_time
                    float(row[1]),        # open
                    float(row[2]),        # high
                    float(row[3]),        # low
                    float(row[4]),        # close
                    float(row[5]),        # volume
                    int(row[6]),          # close_time
                ])
            last_open_time = int(data[-1][0])
            last_close_time = int(data[-1][6])
            if last_close_time >= end_ms - 1 or len(data) < limit_per_call:
                break
            cur = last_close_time + 1
            time.sleep(0.05)
        if not all_rows:
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])
        df = pd.DataFrame(all_rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df


def interval_to_ms(interval: str) -> int:
    """Convert Binance interval string to milliseconds."""
    unit = interval[-1]
    n = int(interval[:-1]) if len(interval) > 1 else 1
    if unit == "m":
        return n * 60 * 1000
    if unit == "h":
        return n * 60 * 60 * 1000
    if unit == "d":
        return n * 24 * 60 * 60 * 1000
    if unit == "w":
        return n * 7 * 24 * 60 * 60 * 1000
    raise ValueError(f"unknown interval: {interval}")
