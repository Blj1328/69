"""kmt.data: Binance klines fetcher with public-api fallback."""
import time
import requests
import pandas as pd

BINANCE_BASE = "https://api.binance.com"
BINANCE_FALLBACK = "https://data-api.binance.vision"

INTERVAL_MS = {
    '1m': 60_000, '3m': 180_000, '5m': 300_000, '15m': 900_000, '30m': 1_800_000,
    '1h': 3_600_000, '2h': 7_200_000, '4h': 14_400_000, '6h': 21_600_000,
    '8h': 28_800_000, '12h': 43_200_000, '1d': 86_400_000, '1w': 604_800_000,
}


class DataFetcher:
    def __init__(self, base: str = BINANCE_BASE, fallback: str = BINANCE_FALLBACK,
                 timeout: int = 30):
        self.base = base
        self.fallback = fallback
        self.timeout = timeout

    def _fetch_chunk(self, symbol, interval, start_ms, end_ms, limit=1000):
        params = {
            'symbol': symbol, 'interval': interval,
            'startTime': start_ms, 'endTime': end_ms, 'limit': limit,
        }
        for url_base in (self.base, self.fallback):
            try:
                r = requests.get(f"{url_base}/api/v3/klines", params=params,
                                 timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                continue
        return None

    def fetch_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int,
                     limit: int = 1000) -> pd.DataFrame:
        """Fetch klines from Binance, paginating until end_ms. Returns OHLCV df."""
        step = INTERVAL_MS[interval] * limit
        all_rows = []
        cur = start_ms
        attempts = 0
        while cur < end_ms and attempts < 2000:
            chunk_end = min(cur + step, end_ms)
            data = self._fetch_chunk(symbol, interval, cur, chunk_end, limit=limit)
            if not data:
                # try one-bar step
                data = self._fetch_chunk(symbol, interval, cur, cur + INTERVAL_MS[interval] * 2, limit=limit)
                if not data:
                    cur += INTERVAL_MS[interval]
                    attempts += 1
                    continue
            all_rows.extend(data)
            last_open = data[-1][0]
            cur = last_open + INTERVAL_MS[interval]
            if len(data) < limit:
                cur = chunk_end + INTERVAL_MS[interval]
            time.sleep(0.05)
            attempts += 1
        if not all_rows:
            return pd.DataFrame()
        df = pd.DataFrame(all_rows, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore',
        ])
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms', utc=True)
        for c in ['open', 'high', 'low', 'close', 'volume', 'quote_volume', 'trades']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.drop_duplicates(subset=['open_time']).sort_values('open_time').reset_index(drop=True)
        df = df.set_index('open_time')
        return df[['open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_volume', 'trades']]
