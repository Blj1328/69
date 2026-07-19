"""数据抓取: DataFetcher (币安公共接口, data-api.binance.vision 作 fallback)."""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests


class DataFetcher:
    PRIMARY = "https://api.binance.com"
    FALLBACK = "https://data-api.binance.vision"

    def __init__(self, primary: Optional[str] = None, fallback: Optional[str] = None):
        self.primary = primary or self.PRIMARY
        self.fallback = fallback or self.FALLBACK

    def _get(self, path: str, params: dict) -> dict:
        last_err = None
        for base in (self.primary, self.fallback):
            url = base + path
            for attempt in range(3):
                try:
                    r = requests.get(url, params=params, timeout=20)
                    if r.status_code == 200:
                        return r.json()
                    last_err = f"{base} HTTP {r.status_code}"
                except Exception as e:
                    last_err = f"{base} {e}"
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"DataFetcher failed: {last_err}")

    def klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """抓取K线, 自动分页(单次1000根)."""
        rows = []
        cur = start_ms
        while cur < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cur,
                "endTime": end_ms,
                "limit": 1000,
            }
            data = self._get("/api/v3/klines", params)
            if not data:
                break
            rows.extend(data)
            last_ct = data[-1][6]
            if last_ct <= cur:
                break
            cur = last_ct + 1
            if len(data) < 1000:
                break
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(
            rows,
            columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "taker_buy_base", "taker_buy_quote", "ignore",
            ],
        )
        for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
        df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce").astype("int64")
        df["trades"] = pd.to_numeric(df["trades"], errors="coerce").astype("int64")
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df

    def resample_to(self, df: pd.DataFrame, interval: str) -> pd.DataFrame:
        """从4h聚合到1d."""
        if interval == "4h" or interval == "1h":
            return df
        if interval == "1d":
            d = df.copy()
            d["date"] = pd.to_datetime(d["open_time"], unit="ms").dt.floor("D")
            agg = d.groupby("date").agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                open_time=("open_time", "first"),
                close_time=("close_time", "last"),
            ).reset_index(drop=True)
            return agg
        return df
