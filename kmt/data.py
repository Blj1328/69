"""kmt.data — 数据抓取 (币安公共接口, fallback data-api.binance.vision)."""
from __future__ import annotations

import time
from typing import Iterable, List, Optional

import pandas as pd
import requests


BINANCE_PRIMARY = "https://api.binance.com"
BINANCE_FALLBACK = "https://data-api.binance.vision"

INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000, "1w": 604_800_000,
}


class DataFetcher:
    def __init__(self, primary: str = BINANCE_PRIMARY, fallback: str = BINANCE_FALLBACK,
                 timeout: float = 15.0, max_retries: int = 3):
        self.primary = primary
        self.fallback = fallback
        self.timeout = timeout
        self.max_retries = max_retries

    def _get(self, path: str, params: dict) -> dict:
        last_err = None
        for host in (self.primary, self.fallback):
            url = host + path
            for attempt in range(self.max_retries):
                try:
                    r = requests.get(url, params=params, timeout=self.timeout)
                    if r.status_code == 200:
                        return r.json()
                    last_err = f"{host} {r.status_code} {r.text[:200]}"
                except Exception as e:
                    last_err = f"{host} {e}"
                time.sleep(0.4)
        raise RuntimeError(f"fetch failed: {last_err}")

    def fetch_klines(self, symbol: str, interval: str,
                     start_ms: int, end_ms: int) -> pd.DataFrame:
        """拉取 [start_ms, end_ms) 区间的 K 线, 自动分页."""
        step = 1000 * INTERVAL_MS[interval]
        all_rows: List[list] = []
        cur = start_ms
        while cur < end_ms:
            params = {
                "symbol": symbol, "interval": interval,
                "startTime": cur, "endTime": end_ms - 1, "limit": 1000,
            }
            data = self._get("/api/v3/klines", params)
            if not data:
                break
            all_rows.extend(data)
            last_open = data[-1][0]
            cur = last_open + INTERVAL_MS[interval]
            if len(data) < 1000:
                break
            time.sleep(0.05)
        if not all_rows:
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close",
                                          "volume", "close_time"])
        df = pd.DataFrame(all_rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "n_trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        df = df[["open_time", "open", "high", "low", "close", "volume", "close_time"]]
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df

    def fetch_multi_tf(self, symbol: str, intervals: Iterable[str],
                       start_ms: int, end_ms: int) -> dict:
        out = {}
        for iv in intervals:
            out[iv] = self.fetch_klines(symbol, iv, start_ms, end_ms)
        return out
