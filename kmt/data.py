"""Binance public data fetcher (data-api.binance.vision as primary)."""
import time
import requests
import pandas as pd

BINANCE_BASE = "https://data-api.binance.vision"


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000) -> pd.DataFrame:
    """Fetch klines from Binance public API (no auth required)."""
    url = f"{BINANCE_BASE}/api/v3/klines"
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
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        if not data:
            break
        all_rows.extend(data)
        last_open = data[-1][0]
        cur = last_open + 1
        if len(data) < limit:
            break
        time.sleep(0.05)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.drop_duplicates(subset=["open_time"]).set_index("open_time")
    return df


class DataFetcher:
    def __init__(self, base: str = BINANCE_BASE):
        self.base = base

    def fetch(self, symbol: str, interval: str, start: str, end: str) -> pd.DataFrame:
        """start, end: 'YYYY-MM-DD' strings (treated as UTC)."""
        start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
        return fetch_klines(symbol, interval, start_ms, end_ms)
