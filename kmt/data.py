"""Binance public data fetcher with multi-base fallback."""
import time
import requests
import pandas as pd


class DataFetcher:
    BASE_URLS = [
        "https://api.binance.com",
        "https://data-api.binance.vision",
        "https://api1.binance.com",
        "https://api2.binance.com",
    ]

    INTERVAL_MS = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
        "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000,
        "4h": 14_400_000, "6h": 21_600_000, "8h": 28_800_000,
        "12h": 43_200_000, "1d": 86_400_000, "1w": 604_800_000,
    }

    def __init__(self, base_urls=None, timeout: int = 30, retries: int = 3):
        self.base_urls = base_urls or self.BASE_URLS
        self.timeout = timeout
        self.retries = retries

    def _get(self, path, params):
        last_err = None
        for base in self.base_urls:
            url = base + path
            for attempt in range(self.retries):
                try:
                    r = requests.get(url, params=params, timeout=self.timeout)
                    if r.status_code == 200:
                        return r.json()
                    elif r.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                    else:
                        last_err = f"{base} HTTP {r.status_code}: {r.text[:200]}"
                except Exception as e:
                    last_err = f"{base} {type(e).__name__}: {e}"
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"All base URLs failed for {path} params={params}: {last_err}")

    def fetch_klines(self, symbol: str, interval: str,
                     start_ms: int, end_ms: int, limit: int = 1000) -> pd.DataFrame:
        """Fetch OHLCV from Binance public API.

        Returns DataFrame with columns: open_time, open, high, low, close, volume,
        quote_volume, close_time, trades.
        """
        if interval not in self.INTERVAL_MS:
            raise ValueError(f"unsupported interval {interval}")
        iv_ms = self.INTERVAL_MS[interval]
        all_rows = []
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
            all_rows.extend(data)
            last_open = data[-1][0]
            # advance one interval past last bar
            cur = last_open + iv_ms
            if len(data) < limit:
                break
            time.sleep(0.05)
        if not all_rows:
            return pd.DataFrame()
        df = pd.DataFrame(all_rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ])
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[c] = pd.to_numeric(df[c])
        df["trades"] = pd.to_numeric(df["trades"])
        # dedupe by open_time
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df[["open_time", "open", "high", "low", "close", "volume",
                  "quote_volume", "close_time", "trades"]]

    def fetch_intervals(self, symbol: str, start_ms: int, end_ms: int,
                        intervals: list) -> dict:
        """Fetch multiple intervals. Returns dict {interval: df}."""
        out = {}
        for iv in intervals:
            df = self.fetch_klines(symbol, iv, start_ms, end_ms)
            if not df.empty:
                out[iv] = df
        return out
