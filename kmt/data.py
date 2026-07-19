"""Data fetcher for Binance public API (data-api.binance.vision as primary, api.binance.com fallback)."""
import time
import requests
import pandas as pd

PRIMARY_URL = "https://data-api.binance.vision"
FALLBACK_URL = "https://api.binance.com"


class DataFetcher:
    def __init__(self, base_url: str = None):
        self.base_url = base_url or PRIMARY_URL

    def _fetch_klines(self, base_url, symbol, interval, start_ms, end_ms, limit=1000):
        url = f"{base_url}/api/v3/klines"
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": limit,
        }
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def fetch_klines(self, symbol, interval, start_ms, end_ms, limit=1000):
        for base in [self.base_url, FALLBACK_URL]:
            try:
                return self._fetch_klines(base, symbol, interval, start_ms, end_ms, limit)
            except Exception:
                continue
        raise RuntimeError(f"Failed to fetch {symbol} {interval} {start_ms}-{end_ms}")

    def fetch_range(self, symbol: str, interval: str, start_str: str, end_str: str) -> pd.DataFrame:
        """Fetch klines between two date strings (UTC), paginating by close_time."""
        start_ms = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000)
        all_rows = []
        cur = start_ms
        attempts = 0
        while cur < end_ms and attempts < 500:
            attempts += 1
            data = self.fetch_klines(symbol, interval, cur, end_ms)
            if not data:
                break
            all_rows.extend(data)
            last_close_time = data[-1][6]
            if last_close_time <= cur:
                break
            cur = last_close_time + 1
            time.sleep(0.05)
        if not all_rows:
            raise RuntimeError(f"No data for {symbol} {interval} {start_str}-{end_str}")
        df = pd.DataFrame(all_rows, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ])
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df
