"""kmt.data - 数据抓取。

币安公共接口 (data-api.binance.vision 作 fallback), 无需 API key。
返回含 close_time 列的 DataFrame, close_time 为 UTC ms timestamp (int)。
"""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests

BINANCE_PRIMARY = "https://api.binance.com"
BINANCE_FALLBACK = "https://data-api.binance.vision"


def _interval_to_ms(interval: str) -> int:
    """4h -> 4*3600*1000, 1d -> 86400000"""
    unit = interval[-1]
    val = int(interval[:-1])
    if unit == "m":
        return val * 60_000
    if unit == "h":
        return val * 3_600_000
    if unit == "d":
        return val * 86_400_000
    raise ValueError(f"Unsupported interval: {interval}")


def _fetch_klines_chunk(base: str, symbol: str, interval: str,
                        start_ms: int, end_ms: int, limit: int = 1000) -> list:
    url = f"{base}/api/v3/klines"
    params = {"symbol": symbol, "interval": interval,
              "startTime": start_ms, "endTime": end_ms, "limit": limit}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int,
                 max_retries: int = 3) -> pd.DataFrame:
    """抓取 K 线, 主接口失败回退到 data-api.binance.vision。
    返回 columns: open_time, open, high, low, close, volume, close_time, ...,
    index = open_time (datetime UTC).
    """
    interval_ms = _interval_to_ms(interval)
    all_rows = []
    cur = start_ms
    base_choices = [BINANCE_PRIMARY, BINANCE_FALLBACK]
    last_err = None
    while cur < end_ms:
        chunk = None
        for base in base_choices:
            for attempt in range(max_retries):
                try:
                    chunk = _fetch_klines_chunk(base, symbol, interval, cur, end_ms)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(0.3)
            if chunk is not None:
                break
        if chunk is None or len(chunk) == 0:
            # 推进避免死循环
            cur += interval_ms * 200
            continue
        all_rows.extend(chunk)
        last_close_time = int(chunk[-1][6])
        if last_close_time <= cur:
            cur += interval_ms * 200
        else:
            cur = last_close_time + 1
        if len(chunk) < 1000:
            break

    if not all_rows:
        raise RuntimeError(f"No data fetched for {symbol} {interval}: {last_err}")

    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore"]
    df = pd.DataFrame(all_rows, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    df.index = df["dt"]
    return df


class DataFetcher:
    """便捷封装, 支持缓存到本地 csv。"""

    def __init__(self, cache_dir: str = "/workspace/.kmt_cache"):
        import os
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def get(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        cache_key = f"{self.cache_dir}/{symbol}_{interval}_{start_ms}_{end_ms}.csv"
        import os
        if os.path.exists(cache_key):
            df = pd.read_csv(cache_key)
            df["open_time"] = df["open_time"].astype("int64")
            df["close_time"] = df["close_time"].astype("int64")
            df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
            df.index = df["dt"]
            return df
        df = fetch_klines(symbol, interval, start_ms, end_ms)
        df.drop(columns=["dt"]).to_csv(cache_key, index=False)
        return df
