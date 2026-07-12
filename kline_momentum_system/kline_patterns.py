"""
宋建毅K线动能理论 - K线形态识别模块
============================================
识别关键K线形态，与MACD动能指标形成共振验证
"""

import numpy as np
from typing import Dict, Tuple
import config as cfg


def identify_big_yang(open_: np.ndarray, high: np.ndarray,
                      low: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    大阳线识别 (宋建毅理论: 强势突破信号)
    条件: 阳线实体占比 >= 70%, 实体涨幅 >= 2%
    """
    if idx < 0:
        return False
    body = close[idx] - open_[idx]
    range_ = high[idx] - low[idx]
    if range_ == 0 or body <= 0:
        return False
    body_ratio = body / range_
    pct_change = body / open_[idx]
    return body_ratio >= cfg.KLINE_BODY_RATIO and pct_change >= cfg.KLINE_BREAK_PCT


def identify_big_yin(open_: np.ndarray, high: np.ndarray,
                     low: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    大阴线识别 (宋建毅理论: 强势下跌信号)
    """
    if idx < 0:
        return False
    body = open_[idx] - close[idx]
    range_ = high[idx] - low[idx]
    if range_ == 0 or body <= 0:
        return False
    body_ratio = body / range_
    pct_change = body / open_[idx]
    return body_ratio >= cfg.KLINE_BODY_RATIO and pct_change >= cfg.KLINE_BREAK_PCT


def identify_hammer(open_: np.ndarray, high: np.ndarray,
                    low: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    锤子线识别 (宋建毅理论: 底部反转信号)
    条件: 下影线 >= 实体 * 2, 上影线很短
    """
    if idx < 0:
        return False
    body = abs(close[idx] - open_[idx])
    lower_shadow = min(open_[idx], close[idx]) - low[idx]
    upper_shadow = high[idx] - max(open_[idx], close[idx])
    if body == 0:
        return False
    return lower_shadow >= body * cfg.KLINE_SHADOW_RATIO and upper_shadow <= body * 0.3


def identify_shooting_star(open_: np.ndarray, high: np.ndarray,
                           low: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    射击之星识别 (宋建毅理论: 顶部反转信号)
    条件: 上影线 >= 实体 * 2, 下影线很短
    """
    if idx < 0:
        return False
    body = abs(close[idx] - open_[idx])
    upper_shadow = high[idx] - max(open_[idx], close[idx])
    lower_shadow = min(open_[idx], close[idx]) - low[idx]
    if body == 0:
        return False
    return upper_shadow >= body * cfg.KLINE_SHADOW_RATIO and lower_shadow <= body * 0.3


def identify_doji(open_: np.ndarray, high: np.ndarray,
                  low: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    十字星识别 (宋建毅理论: 多空平衡/变盘信号)
    条件: 实体占比 < 10%
    """
    if idx < 0:
        return False
    body = abs(close[idx] - open_[idx])
    range_ = high[idx] - low[idx]
    if range_ == 0:
        return False
    return (body / range_) < 0.1


def identify_morning_star(open_: np.ndarray, high: np.ndarray,
                          low: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    启明星形态识别 (宋建毅理论: 强底部反转信号)
    三根K线: 大阴线 + 小实体(跳空低开) + 大阳线(吞没第一根阴线50%以上)
    """
    if idx < 2:
        return False
    # 第一根: 大阴线
    day1_body = open_[idx-2] - close[idx-2]
    day1_range = high[idx-2] - low[idx-2]
    if day1_range == 0 or day1_body <= 0:
        return False
    if day1_body / day1_range < cfg.KLINE_BODY_RATIO:
        return False

    # 第二根: 小实体, 跳空低开
    day2_body = abs(close[idx-1] - open_[idx-1])
    day2_range = high[idx-1] - low[idx-1]
    if day2_range == 0:
        return False
    if day2_body / day2_range > 0.5:
        return False
    if open_[idx-1] >= close[idx-2]:
        return False  # 没有跳空低开

    # 第三根: 大阳线, 收盘超过第一根实体50%
    day3_body = close[idx] - open_[idx]
    day3_range = high[idx] - low[idx]
    if day3_range == 0 or day3_body <= 0:
        return False
    if day3_body / day3_range < cfg.KLINE_BODY_RATIO:
        return False
    if close[idx] < (open_[idx-2] + close[idx-2]) / 2:
        return False  # 没有吞没50%以上

    return True


def identify_evening_star(open_: np.ndarray, high: np.ndarray,
                          low: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    黄昏之星识别 (宋建毅理论: 强顶部反转信号)
    三根K线: 大阳线 + 小实体(跳空高开) + 大阴线(吞没第一根阳线50%以上)
    """
    if idx < 2:
        return False
    # 第一根: 大阳线
    day1_body = close[idx-2] - open_[idx-2]
    day1_range = high[idx-2] - low[idx-2]
    if day1_range == 0 or day1_body <= 0:
        return False
    if day1_body / day1_range < cfg.KLINE_BODY_RATIO:
        return False

    # 第二根: 小实体, 跳空高开
    day2_body = abs(close[idx-1] - open_[idx-1])
    day2_range = high[idx-1] - low[idx-1]
    if day2_range == 0:
        return False
    if day2_body / day2_range > 0.5:
        return False
    if open_[idx-1] <= close[idx-2]:
        return False

    # 第三根: 大阴线, 收盘低于第一根实体50%
    day3_body = open_[idx] - close[idx]
    day3_range = high[idx] - low[idx]
    if day3_range == 0 or day3_body <= 0:
        return False
    if day3_body / day3_range < cfg.KLINE_BODY_RATIO:
        return False
    if close[idx] > (open_[idx-2] + close[idx-2]) / 2:
        return False

    return True


def identify_engulfing_bull(open_: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    看涨吞没形态 (宋建毅理论: 底部反转)
    阳线实体完全吞没前一根阴线实体
    """
    if idx < 1:
        return False
    prev_body = close[idx-1] - open_[idx-1]
    curr_body = close[idx] - open_[idx]
    if prev_body >= 0 or curr_body <= 0:
        return False
    return open_[idx] <= close[idx-1] and close[idx] >= open_[idx-1]


def identify_engulfing_bear(open_: np.ndarray, close: np.ndarray, idx: int) -> bool:
    """
    看跌吞没形态 (宋建毅理论: 顶部反转)
    阴线实体完全吞没前一根阳线实体
    """
    if idx < 1:
        return False
    prev_body = close[idx-1] - open_[idx-1]
    curr_body = close[idx] - open_[idx]
    if prev_body <= 0 or curr_body >= 0:
        return False
    return open_[idx] >= close[idx-1] and close[idx] <= open_[idx-1]


def detect_all_kline_patterns(open_: np.ndarray, high: np.ndarray,
                              low: np.ndarray, close: np.ndarray,
                              idx: int) -> Dict[str, bool]:
    """
    检测所有K线形态，返回信号字典
    宋建毅理论: K线形态需要与MACD动能共振才有效
    """
    return {
        # 单根K线形态
        'big_yang': identify_big_yang(open_, high, low, close, idx),
        'big_yin': identify_big_yin(open_, high, low, close, idx),
        'hammer': identify_hammer(open_, high, low, close, idx),
        'shooting_star': identify_shooting_star(open_, high, low, close, idx),
        'doji': identify_doji(open_, high, low, close, idx),

        # 组合K线形态
        'morning_star': identify_morning_star(open_, high, low, close, idx),
        'evening_star': identify_evening_star(open_, high, low, close, idx),
        'bull_engulfing': identify_engulfing_bull(open_, close, idx),
        'bear_engulfing': identify_engulfing_bear(open_, close, idx),
    }