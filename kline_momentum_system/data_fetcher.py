"""
宋建毅K线动能理论 - 数据获取模块
============================================
支持多数据源: akshare / yfinance / tushare
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional
import config as cfg


def fetch_data_akshare(symbol: str, start: str = None,
                       end: str = None, period: str = 'daily') -> pd.DataFrame:
    """
    使用akshare获取A股数据
    """
    try:
        import akshare as ak

        # 转换symbol格式 (如 '600519' -> 'sh600519' 或直接使用原始格式)
        if symbol.isdigit():
            if symbol.startswith(('60', '68')):
                code = f'sh{symbol}'
            else:
                code = f'sz{symbol}'
        else:
            code = symbol

        start = start or cfg.BACKTEST_START
        end = end or datetime.now().strftime('%Y-%m-%d')

        df = ak.stock_zh_a_hist(symbol=symbol, period=period,
                                start_date=start.replace('-', ''),
                                end_date=end.replace('-', ''),
                                adjust='qfq')  # 前复权

        df = df.rename(columns={
            '日期': 'date',
            '开盘': 'open',
            '收盘': 'close',
            '最高': 'high',
            '最低': 'low',
            '成交量': 'volume',
            '成交额': 'amount',
        })

        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        df = df[['open', 'high', 'low', 'close', 'volume']]
        df = df.astype(float)

        return df

    except ImportError:
        print("akshare未安装，尝试使用yfinance...")
        return fetch_data_yfinance(symbol, start, end)
    except Exception as e:
        print(f"akshare获取数据失败: {e}")
        return fetch_data_yfinance(symbol, start, end)


def fetch_data_yfinance(symbol: str, start: str = None,
                        end: str = None) -> pd.DataFrame:
    """
    使用yfinance获取数据 (支持美股/港股等)
    """
    try:
        import yfinance as yf

        start = start or cfg.BACKTEST_START
        end = end or datetime.now().strftime('%Y-%m-%d')

        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end)

        df = df.rename(columns={
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume',
        })

        df = df[['open', 'high', 'low', 'close', 'volume']]
        return df

    except ImportError:
        raise ImportError("请安装数据源: pip install akshare 或 pip install yfinance")
    except Exception as e:
        raise RuntimeError(f"获取数据失败: {e}")


def fetch_data(symbol: str, start: str = None, end: str = None,
               source: str = None) -> pd.DataFrame:
    """
    统一数据获取接口
    """
    source = source or cfg.DATA_SOURCE

    if source == 'akshare':
        return fetch_data_akshare(symbol, start, end)
    elif source == 'yfinance':
        return fetch_data_yfinance(symbol, start, end)
    else:
        raise ValueError(f"不支持的数据源: {source}")


def generate_synthetic_data(days: int = 500) -> pd.DataFrame:
    """
    生成模拟数据用于测试 (无网络环境时使用)
    模拟具有趋势和震荡特征的股价走势
    """
    np.random.seed(42)

    # 生成日期
    dates = pd.date_range(end=datetime.now(), periods=days, freq='B')

    # 生成价格 (带趋势 + 随机波动)
    returns = np.random.randn(days) * 0.02
    returns[::30] += 0.03  # 周期性趋势
    price = 100 * np.exp(np.cumsum(returns))

    # 生成OHLC
    data = []
    for i in range(days):
        open_p = price[i] * (1 + np.random.randn() * 0.005)
        close_p = price[i] * (1 + np.random.randn() * 0.005)
        high_p = max(open_p, close_p) * (1 + abs(np.random.randn()) * 0.01)
        low_p = min(open_p, close_p) * (1 - abs(np.random.randn()) * 0.01)
        vol = abs(np.random.randn()) * 1000000 + 5000000

        data.append({
            'open': open_p,
            'high': high_p,
            'low': low_p,
            'close': close_p,
            'volume': vol,
        })

    df = pd.DataFrame(data, index=dates)
    return df