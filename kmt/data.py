"""Binance public kline fetcher with data-api.binance.vision fallback."""
from __future__ import annotations
import time
import requests
import pandas as pd


class DataFetcher:
    BASE_URLS = [
        "https://api.binance.com",
        "https://data-api.binance.vision",  # public data mirror, no key
    ]
    KLINES_PATH = "/api/v3/klines"

    def __init__(self, timeout: float = 20.0, retries: int = 3):
        self.timeout = timeout
        self.retries = retries

    def _fetch_chunk(self, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000):
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": limit,
        }
        last_err = None
        for base in self.BASE_URLS:
            url = base + self.KLINES_PATH
            for attempt in range(self.retries):
                try:
                    r = requests.get(url, params=params, timeout=self.timeout)
                    if r.status_code == 200:
                        return r.json()
                    last_err = f"{url} HTTP {r.status_code}: {r.text[:200]}"
                except Exception as e:
                    last_err = f"{url} {type(e).__name__}: {e}"
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"All Binance endpoints failed for {symbol} {interval}: {last_err}")

    def fetch_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        rows = []
        cur = start_ms
        while cur < end_ms:
            chunk = self._fetch_chunk(symbol, interval, cur, end_ms, limit=1000)
            if not chunk:
                break
            rows.extend(chunk)
            last_close = int(chunk[-1][6])  # close_time
            if last_close <= cur:
                break
            cur = last_close + 1
            if len(chunk) < 1000:
                break
            time.sleep(0.15)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ])
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
        df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce").astype("int64")
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df[["open_time", "open", "high", "low", "close", "volume", "close_time"]]


def interval_to_ms(interval: str) -> int:
    unit = interval[-1]
    n = int(interval[:-1])
    mult = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}[unit]
    return n * mult
