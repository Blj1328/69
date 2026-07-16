"""Binance kline fetcher. Uses public endpoints only (no API key needed).

Primary: api.binance.com ; fallback: data-api.binance.vision (public mirror).
"""
from __future__ import annotations

import time
import requests
import pandas as pd

INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
    "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
    "3d": 259_200_000, "1w": 604_800_000,
}


class DataFetcher:
    PRIMARY = "https://api.binance.com"
    FALLBACK = "https://data-api.binance.vision"

    def __init__(self, primary: str | None = None, fallback: str | None = None,
                 timeout: float = 15.0, max_retries: int = 3):
        self.primary = primary or self.PRIMARY
        self.fallback = fallback or self.FALLBACK
        self.timeout = timeout
        self.max_retries = max_retries

    def _get(self, path: str, params: dict) -> dict | list:
        last_err = None
        for base in (self.primary, self.fallback):
            url = base + path
            for attempt in range(self.max_retries):
                try:
                    r = requests.get(url, params=params, timeout=self.timeout)
                    if r.status_code == 200:
                        return r.json()
                    last_err = f"{base} HTTP {r.status_code}: {r.text[:120]}"
                except Exception as e:  # noqa: BLE001
                    last_err = f"{base} {type(e).__name__}: {e}"
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"All endpoints failed for {path}: {last_err}")

    def fetch_klines(self, symbol: str, interval: str, start_ms: int,
                     end_ms: int, limit: int = 1000) -> pd.DataFrame:
        """Fetch klines between [start_ms, end_ms]. Returns sorted DataFrame.

        Columns: open_time, open, high, low, close, volume, close_time
        open_time/close_time are int ms (UTC). OHLCV are floats.
        """
        if interval not in INTERVAL_MS:
            raise ValueError(f"Unsupported interval: {interval}")
        step = INTERVAL_MS[interval] * limit
        cur = start_ms
        rows = []
        while cur < end_ms:
            params = {
                "symbol": symbol, "interval": interval,
                "startTime": cur, "endTime": end_ms, "limit": limit,
            }
            data = self._get("/api/v3/klines", params)
            if not data:
                break
            rows.extend(data)
            last_close = int(data[-1][6])
            if last_close <= cur:
                break
            cur = last_close + 1
            if len(data) < limit:
                break
            time.sleep(0.05)
        if not rows:
            return pd.DataFrame(columns=[
                "open_time", "open", "high", "low", "close", "volume", "close_time"])
        df = pd.DataFrame(rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbav", "tqav", "ignore"])
        df = df[["open_time", "open", "high", "low", "close", "volume", "close_time"]]
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        df = df.drop_duplicates(subset="open_time").sort_values("open_time").reset_index(drop=True)
        return df

    def fetch_history(self, symbol: str, interval: str,
                      start_iso: str, end_iso: str) -> pd.DataFrame:
        """Convenience: ISO date strings -> klines DataFrame."""
        s = int(pd.Timestamp(start_iso, tz="UTC").timestamp() * 1000)
        e = int(pd.Timestamp(end_iso, tz="UTC").timestamp() * 1000)
        return self.fetch_klines(symbol, interval, s, e)
