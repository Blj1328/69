"""Binance kline data fetcher with public fallback."""
import time
import requests
import pandas as pd

BINANCE_PRIMARY = "https://api.binance.com"
BINANCE_FALLBACK = "https://data-api.binance.vision"


class DataFetcher:
    """Fetches Binance klines. Falls back to data-api.binance.vision public mirror."""

    def __init__(self, primary=BINANCE_PRIMARY, fallback=BINANCE_FALLBACK, timeout=30):
        self.primary = primary
        self.fallback = fallback
        self.timeout = timeout

    def fetch_klines(self, symbol, interval, start_ms, end_ms, limit=1000):
        path = "/api/v3/klines"
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": int(start_ms),
            "endTime": int(end_ms),
            "limit": int(limit),
        }
        for base in (self.primary, self.fallback):
            try:
                r = requests.get(base + path, params=params, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                continue
        return []

    def fetch_range(self, symbol, interval, start_str, end_str):
        """Fetch all klines between two ISO date strings (UTC)."""
        start_ms = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000)
        all_rows = []
        cur = start_ms
        while cur < end_ms:
            rows = self.fetch_klines(symbol, interval, cur, end_ms)
            if not rows:
                break
            all_rows.extend(rows)
            last_open = rows[-1][0]
            # Advance past the last received bar
            if last_open <= cur:
                break
            cur = last_open + 1
            if len(rows) < 1000:
                break
            time.sleep(0.15)
        if not all_rows:
            return pd.DataFrame()
        df = pd.DataFrame(all_rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ])
        for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[c] = pd.to_numeric(df[c])
        df["trades"] = pd.to_numeric(df["trades"])
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df[["open_time", "open", "high", "low", "close", "volume",
                   "close_time", "quote_volume", "trades"]]
