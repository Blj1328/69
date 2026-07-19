"""
kmt/data.py
币安K线数据抓取. 主接口 data-api.binance.com, fallback data-api.binance.vision.
"""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests


PRIMARY_BASE = "https://data-api.binance.com"
FALLBACK_BASE = "https://data-api.binance.vision"


def _klines_request(base: str, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000):
    url = f"{base}/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": limit,
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def fetch_klines(
    symbol: str,
    interval: str,
    start_str: str,
    end_str: str,
) -> pd.DataFrame:
    """
    抓取币安现货K线. 自动分页.
    interval: "1m","5m","15m","1h","4h","1d"...
    start_str/end_str: "2024-01-01" or ISO.
    """
    start_ms = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000)

    all_rows: list = []
    cur_start = start_ms
    bases = [PRIMARY_BASE, FALLBACK_BASE]
    base_idx = 0

    while cur_start < end_ms:
        rows = None
        for attempt in range(len(bases)):
            base = bases[(base_idx + attempt) % len(bases)]
            try:
                rows = _klines_request(base, symbol, interval, cur_start, end_ms, limit=1000)
                base_idx = (base_idx + attempt) % len(bases)  # 锁定到当前可用base
                break
            except Exception:
                time.sleep(0.4)
                continue
        if rows is None:
            raise RuntimeError(f"all binance bases failed for {symbol} {interval}")

        if len(rows) == 0:
            break

        all_rows.extend(rows)
        last_open = rows[-1][0]
        # 推进到下一根K线开盘
        cur_start = last_open + 1
        if len(rows) < 1000:
            # 已到末端
            if last_open >= end_ms:
                break

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        all_rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype(int)
    df = df.drop(columns=["ignore"])
    df = df.drop_duplicates(subset=["open_time"]).set_index("open_time").sort_index()
    return df


class DataFetcher:
    """简单缓存封装."""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir
        self._cache: dict[tuple, pd.DataFrame] = {}

    def get(self, symbol: str, interval: str, start_str: str, end_str: str) -> pd.DataFrame:
        key = (symbol, interval, start_str, end_str)
        if key in self._cache:
            return self._cache[key].copy()
        df = fetch_klines(symbol, interval, start_str, end_str)
        self._cache[key] = df.copy()
        return df
