"""
宋建毅K线动能理论 - 交易信号生成模块
============================================
基于MACD动能理论生成买卖信号:
  1. 金叉/死叉信号
  2. 顶背离/底背离信号
  3. K线形态 + MACD共振信号
  4. 多周期共振信号
  5. 量价验证过滤
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
from scipy.signal import argrelextrema
import config as cfg
import indicators as ind
import kline_patterns as kp


def find_local_extrema(series: np.ndarray, order: int = 5,
                       mode: str = 'max') -> np.ndarray:
    """寻找局部极值点索引"""
    if mode == 'max':
        return argrelextrema(series, np.greater, order=order)[0]
    return argrelextrema(series, np.less, order=order)[0]


def detect_golden_cross(dif: np.ndarray, dea: np.ndarray, idx: int) -> bool:
    """
    宋建毅理论: MACD金叉信号
    DIF从下方向上穿越DEA
    """
    if idx < 1:
        return False
    return dif[idx-1] <= dea[idx-1] and dif[idx] > dea[idx]


def detect_death_cross(dif: np.ndarray, dea: np.ndarray, idx: int) -> bool:
    """
    宋建毅理论: MACD死叉信号
    DIF从上方向下穿越DEA
    """
    if idx < 1:
        return False
    return dif[idx-1] >= dea[idx-1] and dif[idx] < dea[idx]


def detect_zero_cross_up(dif: np.ndarray, idx: int) -> bool:
    """
    零轴上穿信号 (宋建毅理论: 空转多信号)
    DIF从零轴下方穿越到上方
    """
    if idx < 1:
        return False
    return dif[idx-1] <= 0 and dif[idx] > 0


def detect_zero_cross_down(dif: np.ndarray, idx: int) -> bool:
    """
    零轴下穿信号 (宋建毅理论: 多转空信号)
    DIF从零轴上方穿越到下方
    """
    if idx < 1:
        return False
    return dif[idx-1] >= 0 and dif[idx] < 0


def detect_divergence(close: np.ndarray, dif: np.ndarray,
                      idx: int, lookback: int = None) -> Dict:
    """
    宋建毅理论核心: MACD背离检测
    顶背离: 价格新高, DIF不新高 → 上涨动能衰竭, 看跌
    底背离: 价格新低, DIF不新低 → 下跌动能衰竭, 看涨
    """
    lookback = lookback or cfg.DIVERGENCE_LOOKBACK
    start = max(0, idx - lookback)

    if idx - start < 20:
        return {'type': None, 'strength': 0}

    price_segment = close[start:idx+1]
    dif_segment = dif[start:idx+1]

    price_peaks = find_local_extrema(price_segment, order=3, mode='max')
    price_valleys = find_local_extrema(price_segment, order=3, mode='min')

    result = {'type': None, 'strength': 0}

    # 顶背离检测
    if len(price_peaks) >= 2:
        last_peak = price_peaks[-1]
        prev_peak = price_peaks[-2]
        if price_segment[last_peak] > price_segment[prev_peak]:
            if dif_segment[last_peak] < dif_segment[prev_peak]:
                # 价格新高但DIF未新高 → 顶背离
                strength = (price_segment[last_peak] / price_segment[prev_peak] -
                            dif_segment[last_peak] / max(abs(dif_segment[prev_peak]), 0.0001))
                if strength > 0.05:
                    result = {'type': 'bearish_divergence', 'strength': min(strength, 1.0)}

    # 底背离检测
    if len(price_valleys) >= 2:
        last_valley = price_valleys[-1]
        prev_valley = price_valleys[-2]
        if price_segment[last_valley] < price_segment[prev_valley]:
            if dif_segment[last_valley] > dif_segment[prev_valley]:
                # 价格新低但DIF未新低 → 底背离
                strength = (dif_segment[last_valley] / max(abs(dif_segment[prev_valley]), 0.0001) -
                            price_segment[last_valley] / price_segment[prev_valley])
                if strength > 0.05:
                    result = {'type': 'bullish_divergence', 'strength': min(strength, 1.0)}

    return result


def validate_volume(volume: np.ndarray, idx: int, vol_ma: np.ndarray,
                    signal_type: str) -> bool:
    """
    宋建毅理论: 成交量验证
    买入信号: 需要缩量止跌后放量反弹
    卖出信号: 需要高位放量滞涨
    """
    if idx < 2 or np.isnan(vol_ma[idx]):
        return False

    if signal_type == 'buy':
        # 缩量 → 放量: 抛压耗尽后资金进场
        prev_vol_ratio = volume[idx-1] / max(vol_ma[idx-1], 1)
        curr_vol_ratio = volume[idx] / max(vol_ma[idx], 1)
        return (prev_vol_ratio <= cfg.VOL_SHRINK_RATIO and
                curr_vol_ratio >= cfg.VOL_EXPAND_RATIO)

    elif signal_type == 'sell':
        # 高位放量滞涨或缩量下跌
        curr_vol_ratio = volume[idx] / max(vol_ma[idx], 1)
        return curr_vol_ratio >= cfg.VOL_EXPAND_RATIO

    return True


def validate_ma_trend(ma_dict: dict, idx: int, signal_type: str) -> bool:
    """
    宋建毅理论: 均线趋势验证
    MA5 > MA20 > MA60: 多头排列
    MA5 < MA20 < MA60: 空头排列
    """
    ma5 = ma_dict['ma5']
    ma20 = ma_dict['ma20']
    ma60 = ma_dict['ma60']

    if idx < 0 or np.isnan(ma5[idx]) or np.isnan(ma20[idx]) or np.isnan(ma60[idx]):
        return False

    if signal_type == 'buy':
        return ma5[idx] > ma20[idx] > ma60[idx]
    elif signal_type == 'sell':
        return ma5[idx] < ma20[idx] < ma60[idx]
    return True


def validate_macd_position(dif: np.ndarray, dea: np.ndarray,
                           idx: int, signal_type: str) -> bool:
    """
    宋建毅理论: MACD位置验证
    买入: DIF在零轴上方或刚上穿零轴
    卖出: DIF在零轴下方或刚下穿零轴
    """
    if signal_type == 'buy':
        return dif[idx] > 0 or detect_zero_cross_up(dif, idx)
    elif signal_type == 'sell':
        return dif[idx] < 0 or detect_zero_cross_down(dif, idx)
    return True


def generate_buy_signal(close: np.ndarray, open_: np.ndarray,
                        high: np.ndarray, low: np.ndarray,
                        volume: np.ndarray, dif: np.ndarray,
                        dea: np.ndarray, macd_bar: np.ndarray,
                        ma_dict: dict, adx: np.ndarray,
                        idx: int) -> Dict:
    """
    宋建毅K线动能理论 - 综合买入信号生成
    ============================================
    信号层级:
      1级: MACD金叉 (基础信号)
      2级: K线形态确认 (增强信号)
      3级: 均线趋势验证 (过滤信号)
      4级: 成交量验证 (确认信号)
      5级: 背离共振 (高阶信号)
    """
    signal = {
        'type': 'buy',
        'strength': 0,
        'reason': [],
        'confidence': 0.0,
    }

    # 基础条件: 市场状态过滤
    market_state = ind.detect_market_state(adx, idx)
    if market_state == 'ranging':
        signal['reason'].append('震荡市: 信号强度减半')
        signal['strength'] -= 2

    # 1级: MACD金叉
    golden_cross = detect_golden_cross(dif, dea, idx)
    zero_up = detect_zero_cross_up(dif, idx)

    if golden_cross:
        signal['strength'] += 3
        signal['reason'].append('MACD金叉')
        if dif[idx] > 0:
            signal['strength'] += 1
            signal['reason'].append('零轴上方金叉(强)')
    elif zero_up:
        signal['strength'] += 2
        signal['reason'].append('DIF上穿零轴')
    else:
        # 检查柱状图变化
        if idx >= 1 and macd_bar[idx] > macd_bar[idx-1] and macd_bar[idx] > 0:
            signal['strength'] += 1
            signal['reason'].append('MACD柱转正放大')

    # 2级: K线形态确认
    patterns = kp.detect_all_kline_patterns(open_, high, low, close, idx)
    if patterns['big_yang']:
        signal['strength'] += 2
        signal['reason'].append('大阳线确认')
    if patterns['hammer']:
        signal['strength'] += 2
        signal['reason'].append('锤子线(底部反转)')
    if patterns['morning_star']:
        signal['strength'] += 3
        signal['reason'].append('启明星(强反转)')
    if patterns['bull_engulfing']:
        signal['strength'] += 2
        signal['reason'].append('看涨吞没')

    # 3级: 均线趋势验证
    if validate_ma_trend(ma_dict, idx, 'buy'):
        signal['strength'] += 2
        signal['reason'].append('均线多头排列')
    elif idx >= 0 and not np.isnan(ma_dict['ma20'][idx]) and close[idx] > ma_dict['ma20'][idx]:
        signal['strength'] += 1
        signal['reason'].append('价格站上MA20')

    # 4级: 成交量验证
    vol_ma = ind.compute_volume_ma(volume)
    if validate_volume(volume, idx, vol_ma, 'buy'):
        signal['strength'] += 2
        signal['reason'].append('量价配合(缩量止跌+放量突破)')

    # 5级: 背离共振 (高阶信号)
    divergence = detect_divergence(close, dif, idx)
    if divergence['type'] == 'bullish_divergence':
        signal['strength'] += 3
        signal['reason'].append(f'底背离共振(强度:{divergence["strength"]:.2f})')

    # 计算置信度
    signal['confidence'] = min(signal['strength'] / 12.0, 1.0)

    # 有效信号阈值
    signal['valid'] = signal['strength'] >= 3

    return signal


def generate_sell_signal(close: np.ndarray, open_: np.ndarray,
                         high: np.ndarray, low: np.ndarray,
                         volume: np.ndarray, dif: np.ndarray,
                         dea: np.ndarray, macd_bar: np.ndarray,
                         ma_dict: dict, adx: np.ndarray,
                         idx: int) -> Dict:
    """
    宋建毅K线动能理论 - 综合卖出信号生成
    """
    signal = {
        'type': 'sell',
        'strength': 0,
        'reason': [],
        'confidence': 0.0,
    }

    market_state = ind.detect_market_state(adx, idx)
    if market_state == 'ranging':
        signal['reason'].append('震荡市: 信号强度减半')
        signal['strength'] -= 2

    # 1级: MACD死叉
    death_cross = detect_death_cross(dif, dea, idx)
    zero_down = detect_zero_cross_down(dif, idx)

    if death_cross:
        signal['strength'] += 3
        signal['reason'].append('MACD死叉')
        if dif[idx] < 0:
            signal['strength'] += 1
            signal['reason'].append('零轴下方死叉(强)')
    elif zero_down:
        signal['strength'] += 2
        signal['reason'].append('DIF下穿零轴')
    else:
        if idx >= 1 and macd_bar[idx] < macd_bar[idx-1] and macd_bar[idx] < 0:
            signal['strength'] += 1
            signal['reason'].append('MACD柱转负放大')

    # 2级: K线形态确认
    patterns = kp.detect_all_kline_patterns(open_, high, low, close, idx)
    if patterns['big_yin']:
        signal['strength'] += 2
        signal['reason'].append('大阴线确认')
    if patterns['shooting_star']:
        signal['strength'] += 2
        signal['reason'].append('射击之星(顶部反转)')
    if patterns['evening_star']:
        signal['strength'] += 3
        signal['reason'].append('黄昏之星(强反转)')
    if patterns['bear_engulfing']:
        signal['strength'] += 2
        signal['reason'].append('看跌吞没')

    # 3级: 均线趋势验证
    if validate_ma_trend(ma_dict, idx, 'sell'):
        signal['strength'] += 2
        signal['reason'].append('均线空头排列')
    elif idx >= 0 and not np.isnan(ma_dict['ma20'][idx]) and close[idx] < ma_dict['ma20'][idx]:
        signal['strength'] += 1
        signal['reason'].append('价格跌破MA20')

    # 4级: 成交量验证
    vol_ma = ind.compute_volume_ma(volume)
    if validate_volume(volume, idx, vol_ma, 'sell'):
        signal['strength'] += 2
        signal['reason'].append('高位放量(主力出货)')

    # 5级: 背离共振
    divergence = detect_divergence(close, dif, idx)
    if divergence['type'] == 'bearish_divergence':
        signal['strength'] += 3
        signal['reason'].append(f'顶背离共振(强度:{divergence["strength"]:.2f})')

    signal['confidence'] = min(signal['strength'] / 12.0, 1.0)
    signal['valid'] = signal['strength'] >= 3

    return signal


def generate_all_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    为整个DataFrame生成所有交易信号
    """
    close = df['close'].values
    open_ = df['open'].values
    high = df['high'].values
    low = df['low'].values
    volume = df['volume'].values

    # 计算所有指标
    dif, dea, macd_bar = ind.compute_macd(close)
    ma_dict = ind.compute_multi_ma(close)
    adx = ind.compute_adx(high, low, close)

    # 存储信号
    signals = []
    for i in range(len(close)):
        buy_sig = generate_buy_signal(close, open_, high, low, volume,
                                      dif, dea, macd_bar, ma_dict, adx, i)
        sell_sig = generate_sell_signal(close, open_, high, low, volume,
                                       dif, dea, macd_bar, ma_dict, adx, i)

        signals.append({
            'buy_signal': buy_sig['valid'],
            'buy_strength': buy_sig['strength'],
            'buy_confidence': buy_sig['confidence'],
            'buy_reason': '|'.join(buy_sig['reason']),
            'sell_signal': sell_sig['valid'],
            'sell_strength': sell_sig['strength'],
            'sell_confidence': sell_sig['confidence'],
            'sell_reason': '|'.join(sell_sig['reason']),
        })

    signal_df = pd.DataFrame(signals, index=df.index)
    return pd.concat([df, signal_df], axis=1)