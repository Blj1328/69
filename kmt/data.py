"""Binance klines fetcher with public-API fallback."""

import time
import numpy as np
import pandas as pd
import requests

BINANCE_PRIMARY = "https://api.binance.com"
BINANCE_FALLBACK = "https://data-api.binance.vision"

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "1w": 604_800_000,
}


class DataFetcher:
    def __init__(self, primary: str = None, fallback: str = None, timeout: int = 30):
        self.primary = primary or BINANCE_PRIMARY
        self.fallback = fallback or BINANCE_FALLBACK
        self.timeout = timeout

    def _get(self, path: str, params: dict):
        last_err = None
        for base in (self.primary, self.fallback):
            try:
                r = requests.get(f"{base}{path}", params=params, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                last_err = f"{base} HTTP {r.status_code}"
            except Exception as e:
                last_err = f"{base} {e!r}"
                continue
        return None

    def fetch_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Fetch klines for [start_ms, end_ms). Returns DataFrame with
        open_time, open, high, low, close, volume, close_time, quote_volume, trades.
        """
        all_data = []
        cur = int(start_ms)
        limit = 1000
        step = INTERVAL_MS[interval]
        guard = 0
        while cur < end_ms and guard < 5000:
            guard += 1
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
            all_data.extend(data)
            last_open = int(data[-1][0])
            if last_open <= cur:
                # no progress, advance by one interval
                cur = cur + step
            else:
                cur = last_open + step
            if len(data) < limit:
                break
            time.sleep(0.05)

        if not all_data:
            return pd.DataFrame()

        df = pd.DataFrame(
            all_data,
            columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "taker_buy_base", "taker_buy_quote", "ignore",
            ],
        )
        for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[c] = df[c].astype(float)
        df["open_time"] = df["open_time"].astype(np.int64)
        df["close_time"] = df["close_time"].astype(np.int64)
        df["trades"] = df["trades"].astype(int)
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df


def resample_to_higher_tf(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Resample a lower-TF OHLCV DataFrame to a higher TF using open_time.

    interval is a string like '1d', '1h', '4h'. We aggregate by floor of open_time.
    """
    if interval in ("1m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "1w"):
        step_ms = INTERVAL_MS[interval]
    else:
        raise ValueError(f"unknown interval {interval}")

    df = df.copy()
    df["bucket"] = (df["open_time"] // step_ms) * step_ms
    grouped = df.groupby("bucket", as_index=False).agg(
        open_time=("open_time", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"),
        trades=("trades", "sum"),
        close_time=("close_time", "max"),
    )
    return grouped.sort_values("open_time").reset_index(drop=True)
