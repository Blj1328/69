"""Binance public klines fetcher.

Primary endpoint: https://data-api.binance.vision  (public, no auth, ideal for backtests).
Fallback: https://api.binance.com
"""
import time
import requests
import pandas as pd


_BASE_PRIMARY = "https://data-api.binance.vision"
_BASE_FALLBACK = "https://api.binance.com"


class DataFetcher:
    def __init__(self, primary: str = _BASE_PRIMARY, fallback: str = _BASE_FALLBACK):
        self.primary = primary
        self.fallback = fallback

    def _get(self, path, params):
        last_err = None
        for base in (self.primary, self.fallback):
            url = f"{base}{path}"
            try:
                r = requests.get(url, params=params, timeout=30)
                if r.status_code == 200:
                    return r.json()
                last_err = f"{base} HTTP {r.status_code}: {r.text[:200]}"
            except Exception as e:  # noqa
                last_err = f"{base} {e}"
            time.sleep(0.15)
        raise RuntimeError(f"DataFetcher failed for {path} {params}: {last_err}")

    def fetch_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000):
        return self._get(
            "/api/v3/klines",
            {"symbol": symbol, "interval": interval, "startTime": start_ms, "endTime": end_ms, "limit": limit},
        )

    def fetch_range(self, symbol: str, interval: str, start: str, end: str) -> pd.DataFrame:
        """Fetch klines covering [start, end) (exclusive on end)."""
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        end_ts = pd.Timestamp(end)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize("UTC")
        start_ms = int(start_ts.timestamp() * 1000)
        end_ms = int(end_ts.timestamp() * 1000)
        all_rows = []
        cur = start_ms
        guard = 0
        while cur < end_ms and guard < 10000:
            guard += 1
            data = self.fetch_klines(symbol, interval, cur, end_ms, limit=1000)
            if not data:
                break
            all_rows.extend(data)
            last_open = int(data[-1][0])
            # Binance returns inclusive of endTime; advance past last open.
            if last_open <= cur:
                cur = last_open + 1
            else:
                cur = last_open + 1
            if len(data) < 1000:
                break
            time.sleep(0.05)
        if not all_rows:
            return pd.DataFrame()
        df = pd.DataFrame(
            all_rows,
            columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
            ],
        )
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        df = df[(df["open_time"] >= start_ts) & (df["open_time"] < end_ts)].reset_index(drop=True)
        return df
