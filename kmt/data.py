"""Data fetcher for Binance klines.

主接口: https://api.binance.com/api/v3/klines
fallback: https://data-api.binance.vision/api/v3/klines (公共, 无需认证)

返回 DataFrame: open_time, open, high, low, close, volume, close_time, ...
索引: close_time (UTC datetime)
"""

import time
from typing import List, Optional

import pandas as pd
import requests

_BINANCE_ENDPOINTS = [
    "https://api.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",
]

_INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


class DataFetcher:
    def __init__(self, timeout: int = 15, retries: int = 3):
        self.timeout = timeout
        self.retries = retries

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
    ) -> pd.DataFrame:
        """拉取 [start_ms, end_ms] 区间的K线。自动分页(每次1000根)。"""
        rows = []
        cur = start_ms
        step = 1000 * _INTERVAL_MS[interval]
        for endpoint in _BINANCE_ENDPOINTS:
            try:
                while cur < end_ms:
                    params = {
                        "symbol": symbol,
                        "interval": interval,
                        "startTime": cur,
                        "endTime": end_ms,
                        "limit": 1000,
                    }
                    ok = False
                    for r in range(self.retries):
                        try:
                            resp = requests.get(endpoint, params=params, timeout=self.timeout)
                            if resp.status_code == 200:
                                data = resp.json()
                                ok = True
                                break
                            elif resp.status_code == 429 or resp.status_code >= 500:
                                time.sleep(1.5 * (r + 1))
                            else:
                                break
                        except requests.RequestException:
                            time.sleep(1.5 * (r + 1))
                    if not ok:
                        break
                    if not data:
                        break
                    rows.extend(data)
                    last_close = data[-1][6]  # close_time
                    cur = last_close + 1
                    if len(data) < 1000:
                        break
                if rows:
                    break
            except Exception:
                continue

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(
            rows,
            columns=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_volume",
                "trades",
                "taker_buy_base",
                "taker_buy_quote",
                "ignore",
            ],
        )
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        # 用 close_time 作为索引(便于共振对齐)
        df = df.set_index("close_time")
        return df[["open_time", "open", "high", "low", "close", "volume"]]

    def fetch_range(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: str,
    ) -> pd.DataFrame:
        """字符串日期 -> DataFrame。"""
        start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
        return self.fetch_klines(symbol, interval, start_ms, end_ms)


def fetch_multi_timeframe(
    symbols: List[str],
    main_interval: str,
    tf_intervals: List[str],
    start: str,
    end: str,
    fetcher: Optional[DataFetcher] = None,
) -> dict:
    """拉取多标的多周期数据。

    返回 {symbol: {interval: DataFrame}}
    """
    fetcher = fetcher or DataFetcher()
    out = {}
    for sym in symbols:
        out[sym] = {}
        for iv in set([main_interval] + list(tf_intervals)):
            df = fetcher.fetch_range(sym, iv, start, end)
            out[sym][iv] = df
    return out
