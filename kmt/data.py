"""数据层: 从币安公共接口抓取 OHLCV K线数据, 支持多周期。

币安 /api/v3/klines 接口无需鉴权, 返回顺序:
[open_time, open, high, low, close, volume, close_time, quote_volume,
 trade_count, taker_buy_base, taker_buy_quote, ignore]
"""
from __future__ import annotations

import time
from typing import Iterable, Optional

import pandas as pd
import requests


INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
    "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000,
    "1d": 86_400_000, "1w": 604_800_000,
}


def _to_utc_ms(ts) -> int:
    """将任意时间戳/字符串转为 UTC 毫秒整数 (兼容 tz-aware/naive)。"""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return int(t.value // 1e6)


def now_utc() -> pd.Timestamp:
    """当前 UTC 时间 (兼容 pandas 3.0)。"""
    return pd.Timestamp.now(tz="UTC")

KLINES_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trade_count",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


class DataFetcher:
    """币安 K线抓取器, 支持主备域名切换与分页拉取。"""

    def __init__(self, base_url: str = "https://api.binance.com",
                 fallback_urls: Optional[Iterable[str]] = None,
                 timeout: int = 15):
        self.endpoints = [base_url] + list(fallback_urls or [])
        # 去重保序
        seen, uniq = set(), []
        for u in self.endpoints:
            if u not in seen:
                seen.add(u); uniq.append(u)
        self.endpoints = uniq
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "kmt-quant/1.0"})

    def _get_klines(self, symbol: str, interval: str,
                    start_ms: int, end_ms: int, limit: int = 1000) -> list:
        """从第一个可用域名拉取一页 K线。"""
        params = {"symbol": symbol, "interval": interval,
                  "startTime": start_ms, "endTime": end_ms, "limit": limit}
        last_err = None
        for base in self.endpoints:
            url = f"{base.rstrip('/')}/api/v3/klines"
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                last_err = f"{base} HTTP {r.status_code}: {r.text[:120]}"
            except requests.RequestException as e:
                last_err = f"{base} {type(e).__name__}: {e}"
        raise RuntimeError(f"所有域名均失败: {last_err}")

    def fetch_ohlcv(self, symbol: str, interval: str,
                    start: str | pd.Timestamp,
                    end: str | pd.Timestamp | None = None) -> pd.DataFrame:
        """抓取 [start, end) 区间的 1根级 OHLCV, 自动分页。

        Args:
            symbol: 交易对, 如 "BTCUSDT"
            interval: K线周期, 如 "1h"
            start: 起始时间 (YYYY-MM-DD 或 timestamp)
            end:   截止时间, 默认当前
        """
        if interval not in INTERVAL_MS:
            raise ValueError(f"不支持的周期: {interval}")
        step_ms = INTERVAL_MS[interval]
        start_ms = _to_utc_ms(start)
        end_ms = _to_utc_ms(end) if end is not None else _to_utc_ms(now_utc())

        all_rows: list = []
        cursor = start_ms
        while cursor < end_ms:
            rows = self._get_klines(symbol, interval, cursor, end_ms, limit=1000)
            if not rows:
                break
            all_rows.extend(rows)
            last_close = int(rows[-1][6])  # close_time
            if len(rows) < 1000:
                break
            cursor = last_close + 1
            time.sleep(0.15)  # 友好限速

        if not all_rows:
            return pd.DataFrame(columns=KLINES_COLUMNS)

        df = pd.DataFrame(all_rows, columns=KLINES_COLUMNS)
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume",
                    "quote_volume", "taker_buy_base", "taker_buy_quote"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["trade_count"] = pd.to_numeric(df["trade_count"], errors="coerce")
        df = df.drop(columns=["ignore"]).drop_duplicates(
            subset="open_time").set_index("open_time").sort_index()
        return df

    def fetch_multi_tf(self, symbol: str, intervals: Iterable[str],
                       start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
        """抓取多周期 K线, 返回 {interval: DataFrame}。"""
        out = {}
        for iv in intervals:
            out[iv] = self.fetch_ohlcv(symbol, iv, start, end)
        return out


def last_n(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """安全取最后 n 行。"""
    if df is None or df.empty:
        return df
    return df.iloc[-n:]
