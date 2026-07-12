"""
宋建毅K线动能理论 - 技术指标计算模块
============================================
实现MACD动能指标、多周期均线系统、ADX趋势强度、成交量分析等
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
import config as cfg


def ema(series: np.ndarray, period: int) -> np.ndarray:
    """计算指数移动平均"""
    result = np.zeros_like(series)
    result[0] = series[0]
    multiplier = 2.0 / (period + 1)
    for i in range(1, len(series)):
        result[i] = (series[i] - result[i-1]) * multiplier + result[i-1]
    return result


def sma(series: np.ndarray, period: int) -> np.ndarray:
    """计算简单移动平均"""
    result = np.full_like(series, np.nan)
    for i in range(period - 1, len(series)):
        result[i] = np.mean(series[i-period+1:i+1])
    return result


def compute_macd(close: np.ndarray, fast: int = None, slow: int = None,
                 signal: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    宋建毅MACD动能指标核心计算
    DIF = EMA(fast) - EMA(slow)
    DEA = EMA(DIF, signal)
    MACD柱 = 2 * (DIF - DEA)
    """
    fast = fast or cfg.MACD_FAST
    slow = slow or cfg.MACD_SLOW
    signal = signal or cfg.MACD_SIGNAL

    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    macd_bar = 2.0 * (dif - dea)

    return dif, dea, macd_bar


def compute_multi_ma(close: np.ndarray) -> dict:
    """计算多周期均线系统 (MA5, MA20, MA60)"""
    return {
        'ma5': sma(close, cfg.MA_SHORT),
        'ma20': sma(close, cfg.MA_MEDIUM),
        'ma60': sma(close, cfg.MA_LONG),
    }


def compute_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                period: int = None) -> np.ndarray:
    """
    计算ADX趋势强度指标
    ADX > 25: 趋势市 (宋建毅理论: 适用MACD动能策略)
    ADX < 20: 震荡市 (宋建毅理论: MACD信号有效性降低)
    """
    period = period or cfg.ADX_PERIOD

    tr = np.zeros_like(close)
    plus_dm = np.zeros_like(close)
    minus_dm = np.zeros_like(close)

    for i in range(1, len(close)):
        tr[i] = max(high[i] - low[i],
                    abs(high[i] - close[i-1]),
                    abs(low[i] - close[i-1]))

        up_move = high[i] - high[i-1]
        down_move = low[i-1] - low[i]

        if up_move > down_move and up_move > 0:
            plus_dm[i] = up_move
        if down_move > up_move and down_move > 0:
            minus_dm[i] = down_move

    tr_ema = ema(tr, period)
    plus_di = 100 * ema(plus_dm, period) / np.where(tr_ema == 0, 1, tr_ema)
    minus_di = 100 * ema(minus_dm, period) / np.where(tr_ema == 0, 1, tr_ema)

    dx = 100 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) == 0, 1, plus_di + minus_di)
    adx = ema(dx, period)

    return adx


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                period: int = 14) -> np.ndarray:
    """计算ATR (平均真实波幅) - 用于止损止盈"""
    tr = np.zeros_like(close)
    for i in range(1, len(close)):
        tr[i] = max(high[i] - low[i],
                    abs(high[i] - close[i-1]),
                    abs(low[i] - close[i-1]))
    return ema(tr, period)


def compute_bollinger(close: np.ndarray, period: int = 20, dev: float = 2.0) -> dict:
    """计算布林带"""
    mid = sma(close, period)
    std = np.zeros_like(close)
    for i in range(period - 1, len(close)):
        std[i] = np.std(close[i-period+1:i+1])
    return {
        'upper': mid + dev * std,
        'mid': mid,
        'lower': mid - dev * std,
        'width': (2 * dev * std) / np.where(mid == 0, 1, mid)
    }


def compute_volume_ma(volume: np.ndarray, period: int = None) -> np.ndarray:
    """计算成交量均线"""
    return sma(volume, period or cfg.VOL_MA_PERIOD)


def compute_obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """计算OBV能量潮 - 验证量价配合"""
    obv = np.zeros_like(close)
    obv[0] = volume[0]
    for i in range(1, len(close)):
        if close[i] > close[i-1]:
            obv[i] = obv[i-1] + volume[i]
        elif close[i] < close[i-1]:
            obv[i] = obv[i-1] - volume[i]
        else:
            obv[i] = obv[i-1]
    return obv


def compute_momentum_kline(open_: np.ndarray, high: np.ndarray,
                           low: np.ndarray, close: np.ndarray,
                           volume: np.ndarray) -> dict:
    """
    计算动能K线指标 (宋建毅理论核心)
    综合K线实体、影线、成交量计算动能强度
    """
    n = len(close)
    body = np.abs(close - open_)
    upper_shadow = high - np.maximum(open_, close)
    lower_shadow = np.minimum(open_, close) - low
    total_range = high - low

    # 动能强度 = 实体占比 * 成交量变化率
    body_ratio = np.divide(body, np.where(total_range == 0, 0.001, total_range),
                           out=np.zeros_like(body), where=total_range != 0)

    vol_ma = compute_volume_ma(volume)
    vol_ratio = np.divide(volume, np.where(vol_ma == 0, 1, vol_ma),
                          out=np.ones_like(volume), where=vol_ma != 0)

    # 方向判定
    direction = np.where(close > open_, 1, -1)

    # 动能得分 (0-100)
    momentum_score = body_ratio * np.minimum(vol_ratio, 3.0) * 50 * direction

    return {
        'body': body,
        'body_ratio': body_ratio,
        'upper_shadow': upper_shadow,
        'lower_shadow': lower_shadow,
        'total_range': total_range,
        'momentum_score': momentum_score,
        'vol_ratio': vol_ratio,
    }


def detect_market_state(adx: np.ndarray, idx: int) -> str:
    """
    宋建毅理论: 市场状态识别
    趋势市 → 适用MACD动能策略
    震荡市 → MACD信号有效性降低，需谨慎
    """
    if idx < 0 or idx >= len(adx) or np.isnan(adx[idx]):
        return 'unknown'
    if adx[idx] > cfg.ADX_TREND_THRESHOLD:
        return 'trending'
    elif adx[idx] < cfg.ADX_RANGE_THRESHOLD:
        return 'ranging'
    return 'transitional'