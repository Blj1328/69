"""kmt.data - Binance OHLCV 数据抓取 (主接口 + 公共数据 fallback)。"""
from __future__ import annotations
import os
import json
import time
from pathlib import Path
from typing import Optional
import requests
import pandas as pd
import numpy as np


# 主接口 + 公共数据 fallback (公共数据无需 API key, 适合 CI)
PRIMARY_BASE = "https://api.binance.com"
FALLBACK_BASE = "https://data-api.binance.vision"
KLINES_PATH = "/api/v3/klines"

CACHE_DIR = Path("/workspace/.cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _parse_klines(raw) -> pd.DataFrame:
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "n_trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df["quote_volume"] = df["quote_volume"].astype(float)
    df["n_trades"] = df["n_trades"].astype(int)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_convert("UTC")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True).dt.tz_convert("UTC")
    df = df.set_index("close_time")
    df.index.name = "close_time"
    return df[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "n_trades"]]


def _fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int,
                  base: str, session: requests.Session, limit: int = 1000) -> list:
    url = base + KLINES_PATH
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": limit,
    }
    r = session.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_ohlcv(symbol: str, interval: str, start: str, end: str,
                use_cache: bool = True) -> pd.DataFrame:
    """抓取 OHLCV 数据, 自动分页 + fallback。

    symbol  : 如 "BTCUSDT"
    interval: 如 "4h" / "1d"
    start/end: ISO 字符串或 "YYYY-MM-DD"
    """
    cache_key = f"{symbol}_{interval}_{start}_{end}.parquet"
    cache_path = CACHE_DIR / cache_key
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    start_ms = int(start_ts.timestamp() * 1000)
    end_ms = int(end_ts.timestamp() * 1000)

    session = requests.Session()
    session.headers.update({"User-Agent": "kmt-data-fetcher/1.0"})

    all_raw = []
    cur_ms = start_ms
    bases = [PRIMARY_BASE, FALLBACK_BASE]
    base_idx = 0

    while cur_ms < end_ms:
        success = False
        for try_idx in range(2):
            base = bases[(base_idx + try_idx) % len(bases)]
            try:
                chunk = _fetch_klines(symbol, interval, cur_ms, end_ms, base, session)
                if chunk:
                    all_raw.extend(chunk)
                    last_close_ms = int(chunk[-1][6])
                    cur_ms = last_close_ms + 1
                    success = True
                    base_idx = (base_idx + try_idx) % len(bases)  # 切换到成功的 base
                    break
                else:
                    success = True  # 空响应也视为完成
                    break
            except Exception as e:
                print(f"[data] {base} 失败: {e}")
                continue
        if not success:
            print(f"[data] {symbol} {interval} 抓取失败 @ {cur_ms}, 跳过")
            cur_ms += 86400000  # 跳过 1 天
        # 礼貌延迟
        time.sleep(0.05)

    if not all_raw:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume", "quote_volume", "n_trades"])

    df = _parse_klines(all_raw)
    # 去重
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()
    df = df[(df.index >= start_ts) & (df.index <= end_ts)]

    if use_cache:
        try:
            df.to_parquet(cache_path)
        except Exception as e:
            print(f"[data] 缓存写入失败: {e}")

    return df


class DataFetcher:
    """便捷封装的数据抓取器。"""
    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_dir = CACHE_DIR

    def fetch(self, symbol: str, interval: str, start: str, end: str,
              use_cache: bool = True) -> pd.DataFrame:
        old_cache = CACHE_DIR
        # 简化: 始终用全局 CACHE_DIR
        return fetch_ohlcv(symbol, interval, start, end, use_cache=use_cache)


if __name__ == "__main__":
    df = fetch_ohlcv("BTCUSDT", "4h", "2024-01-01", "2024-02-01")
    print(f"BTCUSDT 4h: {len(df)} bars")
    print(df.head(3))
    print(df.tail(3))
