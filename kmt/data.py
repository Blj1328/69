"""Binance K-line data fetcher with public API fallback.

主: https://api.binance.com
备: https://data-api.binance.vision (公共数据接口, 无地域限制)
"""
import requests
import pandas as pd
import time
from typing import Optional


class DataFetcher:
    PRIMARY = "https://api.binance.com"
    FALLBACK = "https://data-api.binance.vision"

    def __init__(self, primary: str = None, fallback: str = None, timeout: int = 15):
        self.primary = primary or self.PRIMARY
        self.fallback = fallback or self.FALLBACK
        self.timeout = timeout

    def _fetch_page(self, url: str, params: dict, max_retries: int = 3):
        for attempt in range(max_retries):
            try:
                r = requests.get(url, params=params, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (451, 403):
                    return None  # 法域限制, 切换fallback
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return None

    def fetch_klines(self, symbol: str, interval: str,
                     start_ms: int, end_ms: int,
                     limit: int = 1000) -> pd.DataFrame:
        """抓取K线. interval: '1d','4h','1h'等. 时间戳毫秒.

        返回: DataFrame(open_time, open, high, low, close, volume, close_time)
        """
        all_data = []
        cur_start = start_ms
        url = f"{self.primary}/api/v3/klines"
        use_fallback = False

        while cur_start < end_ms:
            params = {
                'symbol': symbol,
                'interval': interval,
                'startTime': cur_start,
                'endTime': end_ms,
                'limit': limit,
            }
            data = self._fetch_page(url, params)
            if data is None and not use_fallback:
                url = f"{self.fallback}/api/v3/klines"
                use_fallback = True
                data = self._fetch_page(url, params)
            if data is None or len(data) == 0:
                break

            all_data.extend(data)
            last_close = data[-1][6]
            cur_start = last_close + 1
            if len(data) < limit:
                break

        if not all_data:
            return pd.DataFrame()

        df = pd.DataFrame(all_data, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        for col in ['open', 'high', 'low', 'close', 'volume', 'quote_volume']:
            df[col] = df[col].astype(float)
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms', utc=True)
        df = df.drop_duplicates(subset=['open_time']).reset_index(drop=True)
        return df[['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time']]


def to_ms(dt_str: str) -> int:
    """'2024-01-01' → 毫秒时间戳."""
    return int(pd.Timestamp(dt_str, tz='UTC').timestamp() * 1000)
