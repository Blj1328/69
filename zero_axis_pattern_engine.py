#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║     宋建毅K线动能理论 — 归零轴形态策略信号引擎 V4.2                         ║
║     Song Jianyi Kinetic Energy Theory — Zero-Axis Pattern Engine            ║
║                                                                              ║
║     核心聚焦: 归零轴形态 (Zero-Axis Patterns)                                ║
║     理论基石: 时间产生能量 → 能量推动形态 → 形态驱动K线运行                   ║
║     零轴定义: EMA52 = 零轴 (多空分界线)                                      ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

【归零轴形态体系】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
一、零轴金叉形态
二、完美归0轴
三、零轴黏合
四、零轴倒挂
五、归零轴反弹
六、归零轴反抽
七、零轴二次金叉
八、零轴下金叉反弹
九、零轴上死叉回踩
十、零轴能量衰竭
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from enum import Enum, auto
from datetime import datetime
from collections import deque
import json
import logging

# ============================================================
# 归零轴形态枚举
# ============================================================

class ZeroAxisPattern(Enum):
    """归零轴核心形态"""
    ZERO_AXIS_GOLDEN_CROSS = "零轴金叉"
    PERFECT_ZERO_RETURN = "完美归0轴"
    DOUBLE_GOLDEN_CROSS = "零轴二次金叉"
    ZERO_AXIS_ADHESION_UP = "零轴黏合向上"
    ZERO_AXIS_ADHESION_DOWN = "零轴黏合向下"
    ZERO_AXIS_INVERSION_BULL = "零轴倒挂(多头陷阱)"
    ZERO_AXIS_INVERSION_BEAR = "零轴倒挂(空头陷阱)"
    ZERO_AXIS_REBOUND = "归零轴反弹"
    ZERO_AXIS_PULLBACK = "归零轴反抽"
    BELOW_ZERO_GC_REBOUND = "零轴下金叉反弹"
    ABOVE_ZERO_DC_PULLBACK = "零轴上死叉回踩"
    ZERO_AXIS_ENERGY_EXHAUSTION = "零轴能量衰竭"


class ZeroAxisSignalType(Enum):
    """归零轴信号类型"""
    STRONG_BUY = "强烈买入"
    BUY = "买入"
    WEAK_BUY = "观察买入"
    STRONG_SELL = "强烈卖出"
    SELL = "卖出"
    WEAK_SELL = "观察卖出"
    HOLD = "持仓观望"
    NO_SIGNAL = "无信号"


# ============================================================
# 归零轴形态结果
# ============================================================

@dataclass
class ZeroAxisPatternResult:
    """归零轴形态检测结果"""
    pattern: ZeroAxisPattern
    signal_type: ZeroAxisSignalType
    confidence: float           # 0-1
    strength: int               # 1-5星

    description: str
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float

    zero_axis_distance: float   # 距零轴距离
    macd_zero_distance: float   # MACD距零轴距离
    ema52_slope: float          # EMA52斜率

    energy_score: float
    conservation_score: float

    trigger_conditions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'pattern': self.pattern.value,
            'signal_type': self.signal_type.value,
            'confidence': round(self.confidence, 4),
            'strength': self.strength,
            'description': self.description,
            'entry_price': round(self.entry_price, 6),
            'stop_loss': round(self.stop_loss, 6),
            'tp1': round(self.take_profit_1, 6),
            'tp2': round(self.take_profit_2, 6),
            'tp3': round(self.take_profit_3, 6),
            'zero_axis_distance': round(self.zero_axis_distance, 6),
            'energy_score': round(self.energy_score, 6),
            'conservation_score': round(self.conservation_score, 6),
            'trigger_conditions': self.trigger_conditions
        }


# ============================================================
# 指标计算工具
# ============================================================

def calculate_ema(series: pd.Series, span: int) -> pd.Series:
    """计算指数移动平均"""
    return series.ewm(span=span, adjust=False).mean()


def calculate_macd(close: pd.Series,
                   fast: int = 12,
                   slow: int = 26,
                   signal: int = 9) -> pd.DataFrame:
    """计算MACD指标: DIF, DEA, HIST"""
    ema_fast = calculate_ema(close, fast)
    ema_slow = calculate_ema(close, slow)
    dif = ema_fast - ema_slow
    dea = calculate_ema(dif, signal)
    hist = 2 * (dif - dea)
    return pd.DataFrame({
        'dif': dif,
        'dea': dea,
        'hist': hist
    })


def calculate_atr(high: pd.Series,
                  low: pd.Series,
                  close: pd.Series,
                  period: int = 14) -> pd.Series:
    """计算ATR平均真实波幅"""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def calculate_indicators(df: pd.DataFrame,
                         ema_period: int = 52,
                         macd_fast: int = 12,
                         macd_slow: int = 26,
                         macd_signal: int = 9,
                         atr_period: int = 14) -> pd.DataFrame:
    """
    为DataFrame计算全部所需指标

    输入列: open, high, low, close, volume
    输出新增: ema52, dif, dea, hist, atr, volume_ma
    """
    df = df.copy()
    df['ema52'] = calculate_ema(df['close'], ema_period)
    df['ema52_prev'] = df['ema52'].shift(1)

    macd = calculate_macd(df['close'], macd_fast, macd_slow, macd_signal)
    df['dif'] = macd['dif']
    df['dea'] = macd['dea']
    df['hist'] = macd['hist']
    df['hist_prev'] = df['hist'].shift(1)

    df['atr'] = calculate_atr(df['high'], df['low'], df['close'], atr_period)
    df['volume_avg'] = df['volume'].rolling(window=20).mean()

    return df


# ============================================================
# 归零轴形态引擎
# ============================================================

class ZeroAxisPatternEngine:
    """
    宋建毅K线动能理论 — 归零轴形态策略信号引擎

    核心思想:
    - EMA52 = 零轴 = 多空分界线
    - MACD黄白线归0轴 = 能量归零 = 变盘临界点
    - 价格在零轴附近的行为决定方向选择
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

        self.thresholds = {
            'price_deviation': self.config.get('price_deviation', 0.025),
            'macd_deviation': self.config.get('macd_deviation', 0.15),
            'adhesion_diff': self.config.get('adhesion_diff', 0.05),
            'adhesion_count': self.config.get('adhesion_count', 5),
            'inversion_threshold': self.config.get('inversion_threshold', 0.1),
            'exhaustion_crosses': self.config.get('exhaustion_crosses', 3),
            'exhaustion_lookback': self.config.get('exhaustion_lookback', 10),
            'double_gc_lookback': self.config.get('double_gc_lookback', 30),
        }

        self.logger = logging.getLogger('ZeroAxisEngine')

    # ========================================================
    # 公共工具方法
    # ========================================================

    def _price_near_zero_axis(self, close: float, ema52: float) -> bool:
        """价格是否接近零轴 (EMA52)"""
        if ema52 == 0:
            return False
        return abs(close - ema52) / ema52 < self.thresholds['price_deviation']

    def _macd_near_zero_axis(self, dif: float, dea: float) -> bool:
        """MACD是否接近零轴"""
        return abs(dif) < self.thresholds['macd_deviation'] and \
               abs(dea) < self.thresholds['macd_deviation']

    def _ema52_slope(self, ema52_current: float, ema52_prev: float) -> float:
        """计算EMA52斜率 (%)"""
        if ema52_prev == 0 or pd.isna(ema52_prev):
            return 0.0
        return (ema52_current - ema52_prev) / ema52_prev * 100

    def _calculate_tp_sl(self, entry: float, atr: float, direction: str) -> Dict:
        """计算止盈止损"""
        if atr <= 0 or pd.isna(atr):
            atr = entry * 0.01

        if direction == 'LONG':
            return {
                'stop': entry - atr * 2,
                'tp1': entry + atr * 1,
                'tp2': entry + atr * 2,
                'tp3': entry + atr * 3,
            }
        else:
            return {
                'stop': entry + atr * 2,
                'tp1': entry - atr * 1,
                'tp2': entry - atr * 2,
                'tp3': entry - atr * 3,
            }

    # ========================================================
    # 主入口: 单根K线形态检测
    # ========================================================

    def detect_all_patterns(self,
                           close: float,
                           high: float,
                           low: float,
                           ema52: float,
                           ema52_prev: float,
                           dif: float,
                           dea: float,
                           hist: float,
                           hist_prev: float,
                           atr: float,
                           volume: float,
                           volume_avg: float,
                           history: Optional[List[Dict]] = None) -> List[ZeroAxisPatternResult]:
        """
        检测所有归零轴形态

        Args:
            close, high, low: 当前价格
            ema52, ema52_prev: 当前/前一根EMA52
            dif, dea, hist: MACD指标
            hist_prev: 前一根MACD柱
            atr: 平均真实波幅
            volume, volume_avg: 当前/平均成交量
            history: 历史K线数据 (用于黏合/二次金叉检测)

        Returns:
            List[ZeroAxisPatternResult] 检测到的形态列表
        """
        if history is None:
            history = []

        results = []

        # 1. 零轴金叉
        r = self._detect_zero_axis_golden_cross(
            close, ema52, ema52_prev, dif, dea, hist, hist_prev, atr, volume, volume_avg
        )
        if r:
            results.append(r)

        # 2. 完美归0轴
        r = self._detect_perfect_zero_return(
            close, ema52, dif, dea, hist, hist_prev, atr
        )
        if r:
            results.append(r)

        # 3. 零轴黏合
        r = self._detect_zero_axis_adhesion(
            close, ema52, dif, dea, hist, atr, history
        )
        if r:
            results.append(r)

        # 4. 零轴倒挂
        r = self._detect_zero_axis_inversion(
            close, ema52, dif, dea, hist, atr
        )
        if r:
            results.append(r)

        # 5. 归零轴反弹
        r = self._detect_zero_axis_rebound(
            close, ema52, ema52_prev, hist, hist_prev, atr, volume, volume_avg
        )
        if r:
            results.append(r)

        # 6. 归零轴反抽
        r = self._detect_zero_axis_pullback(
            close, ema52, ema52_prev, hist, hist_prev, atr, volume, volume_avg
        )
        if r:
            results.append(r)

        # 7. 零轴二次金叉
        r = self._detect_double_golden_cross(
            close, ema52, dif, dea, hist, atr, history
        )
        if r:
            results.append(r)

        # 8. 零轴下金叉反弹
        r = self._detect_below_zero_gc_rebound(
            close, ema52, dif, dea, hist, hist_prev, atr
        )
        if r:
            results.append(r)

        # 9. 零轴上死叉回踩
        r = self._detect_above_zero_dc_pullback(
            close, ema52, dif, dea, hist, hist_prev, atr
        )
        if r:
            results.append(r)

        # 10. 零轴能量衰竭
        r = self._detect_zero_axis_exhaustion(
            close, ema52, dif, dea, hist, history
        )
        if r:
            results.append(r)

        return sorted(results, key=lambda x: x.confidence, reverse=True)

    # ========================================================
    # DataFrame 批量检测入口
    # ========================================================

    def detect_from_dataframe(self,
                              df: pd.DataFrame,
                              min_confidence: float = 0.6) -> pd.DataFrame:
        """
        对完整DataFrame逐行检测归零轴形态

        输入df必须包含: open, high, low, close, volume
        输出每行新增: patterns (List[Dict]), top_signal (str)
        """
        df = calculate_indicators(df)
        records = df.to_dict('records')

        signals = []
        top_signals = []

        for i, row in enumerate(records):
            if i < 55:  # 指标需要足够历史数据
                signals.append([])
                top_signals.append('NO_SIGNAL')
                continue

            history = records[max(0, i - 50):i]

            results = self.detect_all_patterns(
                close=float(row['close']),
                high=float(row['high']),
                low=float(row['low']),
                ema52=float(row['ema52']),
                ema52_prev=float(row['ema52_prev']),
                dif=float(row['dif']),
                dea=float(row['dea']),
                hist=float(row['hist']),
                hist_prev=float(row['hist_prev']),
                atr=float(row['atr']),
                volume=float(row['volume']),
                volume_avg=float(row['volume_avg']),
                history=history
            )

            results = [r for r in results if r.confidence >= min_confidence]
            signals.append([r.to_dict() for r in results])

            if results:
                top = results[0]
                if 'BUY' in top.signal_type.name:
                    top_signals.append('BUY')
                elif 'SELL' in top.signal_type.name:
                    top_signals.append('SELL')
                else:
                    top_signals.append('HOLD')
            else:
                top_signals.append('NO_SIGNAL')

        df['patterns'] = signals
        df['top_signal'] = top_signals
        return df

    # ========================================================
    # 形态1: 零轴金叉 ★★★★★
    # ========================================================

    def _detect_zero_axis_golden_cross(self,
                                       close: float,
                                       ema52: float,
                                       ema52_prev: float,
                                       dif: float,
                                       dea: float,
                                       hist: float,
                                       hist_prev: float,
                                       atr: float,
                                       volume: float,
                                       volume_avg: float) -> Optional[ZeroAxisPatternResult]:
        """
        零轴金叉形态检测
        """
        if pd.isna(hist) or pd.isna(hist_prev):
            return None

        golden_cross = hist > 0 and hist_prev < 0
        if not golden_cross:
            return None

        near_zero = abs(hist_prev) < self.thresholds['macd_deviation']
        price_above_ema = close > ema52 * 1.01
        volume_confirm = volume > volume_avg * 0.8 if not pd.isna(volume_avg) else False

        confidence = 0.0
        conditions = []

        if golden_cross:
            confidence += 0.4
            conditions.append("MACD柱由负转正(金叉)")

        if near_zero:
            confidence += 0.25
            conditions.append("金叉发生在零轴附近")
        else:
            confidence += 0.1
            conditions.append("金叉但不在零轴附近")

        if price_above_ema:
            confidence += 0.25
            conditions.append("价格站稳EMA52上方")
        else:
            confidence -= 0.15
            conditions.append("价格未站稳EMA52")

        if volume_confirm:
            confidence += 0.1
            conditions.append("成交量配合")

        if near_zero and price_above_ema:
            strength = 5
            signal_type = ZeroAxisSignalType.STRONG_BUY
            description = "零轴附近金叉+价格站稳EMA52，强烈多头信号"
        elif golden_cross and price_above_ema:
            strength = 4
            signal_type = ZeroAxisSignalType.BUY
            description = "金叉+价格站稳，多头信号"
        else:
            strength = 3
            signal_type = ZeroAxisSignalType.WEAK_BUY
            description = "金叉信号，但条件不完全满足"

        if confidence < 0.6:
            return None

        tp_sl = self._calculate_tp_sl(close, atr, 'LONG')
        ema_slope = self._ema52_slope(ema52, ema52_prev)

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.ZERO_AXIS_GOLDEN_CROSS,
            signal_type=signal_type,
            confidence=min(confidence, 0.98),
            strength=strength,
            description=description,
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=ema_slope,
            energy_score=abs(hist) * 10,
            conservation_score=0.9 if near_zero else 0.7,
            trigger_conditions=conditions
        )

    # ========================================================
    # 形态2: 完美归0轴 ★★★★★
    # ========================================================

    def _detect_perfect_zero_return(self,
                                    close: float,
                                    ema52: float,
                                    dif: float,
                                    dea: float,
                                    hist: float,
                                    hist_prev: float,
                                    atr: float) -> Optional[ZeroAxisPatternResult]:
        """
        完美归0轴形态检测
        """
        price_near = self._price_near_zero_axis(close, ema52)
        macd_near = self._macd_near_zero_axis(dif, dea)

        if not (price_near and macd_near):
            return None

        if pd.isna(hist) or pd.isna(hist_prev):
            return None

        if hist > hist_prev and hist > 0:
            direction = 'LONG'
            signal_type = ZeroAxisSignalType.STRONG_BUY
            description = "完美归0轴后MACD柱递增，强反弹信号"
            strength = 5
        elif hist < hist_prev and hist < 0:
            direction = 'SHORT'
            signal_type = ZeroAxisSignalType.STRONG_SELL
            description = "完美归0轴后MACD柱递减，强反抽信号"
            strength = 5
        else:
            return None

        confidence = 0.85
        tp_sl = self._calculate_tp_sl(close, atr, direction)

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.PERFECT_ZERO_RETURN,
            signal_type=signal_type,
            confidence=confidence,
            strength=strength,
            description=description,
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=0,
            energy_score=abs(hist) * 5,
            conservation_score=0.95,
            trigger_conditions=[
                f"价格归0轴: {price_near}",
                f"MACD归0轴: {macd_near}",
                f"MACD柱方向: {'递增' if hist > hist_prev else '递减'}"
            ]
        )

    # ========================================================
    # 形态3: 零轴黏合 ★★★★☆
    # ========================================================

    def _detect_zero_axis_adhesion(self,
                                   close: float,
                                   ema52: float,
                                   dif: float,
                                   dea: float,
                                   hist: float,
                                   atr: float,
                                   history: List[Dict]) -> Optional[ZeroAxisPatternResult]:
        """
        零轴黏合形态检测
        """
        need = self.thresholds['adhesion_count']
        if len(history) < need:
            return None

        adhesion_count = 0
        lookback = history[-need:]
        for h in lookback:
            h_dif = h.get('dif', 0)
            h_dea = h.get('dea', 0)
            if pd.isna(h_dif) or pd.isna(h_dea):
                continue
            diff = abs(h_dif - h_dea)
            near_zero = abs(h_dif) < self.thresholds['macd_deviation'] * 0.7
            if diff < self.thresholds['adhesion_diff'] and near_zero:
                adhesion_count += 1

        current_separation = abs(dif - dea) > self.thresholds['adhesion_diff']

        if adhesion_count < need - 1:
            return None
        if not current_separation:
            return None

        if dif > dea and close > ema52:
            direction = 'LONG'
            signal_type = ZeroAxisSignalType.BUY
            description = f"零轴黏合后向上分离，变盘向上 ({adhesion_count}根黏合)"
            pattern = ZeroAxisPattern.ZERO_AXIS_ADHESION_UP
        elif dif < dea and close < ema52:
            direction = 'SHORT'
            signal_type = ZeroAxisSignalType.SELL
            description = f"零轴黏合后向下分离，变盘向下 ({adhesion_count}根黏合)"
            pattern = ZeroAxisPattern.ZERO_AXIS_ADHESION_DOWN
        else:
            return None

        confidence = 0.75 + (adhesion_count - 3) * 0.03
        tp_sl = self._calculate_tp_sl(close, atr, direction)

        return ZeroAxisPatternResult(
            pattern=pattern,
            signal_type=signal_type,
            confidence=min(confidence, 0.92),
            strength=4,
            description=description,
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=0,
            energy_score=abs(hist) * 8,
            conservation_score=0.8,
            trigger_conditions=[
                f"连续{adhesion_count}根K线黏合",
                f"当前分离: DIF-DEA={abs(dif-dea):.4f}",
                f"方向: {'向上' if direction == 'LONG' else '向下'}"
            ]
        )

    # ========================================================
    # 形态4: 零轴倒挂 ★★★★☆
    # ========================================================

    def _detect_zero_axis_inversion(self,
                                    close: float,
                                    ema52: float,
                                    dif: float,
                                    dea: float,
                                    hist: float,
                                    atr: float) -> Optional[ZeroAxisPatternResult]:
        """
        零轴倒挂形态检测
        """
        if hist > 0 and dif < 0:
            signal_type = ZeroAxisSignalType.WEAK_BUY
            description = "零轴倒挂: MACD柱在上但DIF在下，空头陷阱，等待确认"
            pattern = ZeroAxisPattern.ZERO_AXIS_INVERSION_BULL
            direction = 'LONG'
            confidence = 0.65
        elif hist < 0 and dif > 0:
            signal_type = ZeroAxisSignalType.WEAK_SELL
            description = "零轴倒挂: MACD柱在下但DIF在上，多头陷阱，等待确认"
            pattern = ZeroAxisPattern.ZERO_AXIS_INVERSION_BEAR
            direction = 'SHORT'
            confidence = 0.65
        else:
            return None

        tp_sl = self._calculate_tp_sl(close, atr, direction)

        return ZeroAxisPatternResult(
            pattern=pattern,
            signal_type=signal_type,
            confidence=confidence,
            strength=4,
            description=description,
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=0,
            energy_score=abs(hist) * 3,
            conservation_score=0.5,
            trigger_conditions=[
                f"MACD柱: {'正' if hist > 0 else '负'}",
                f"DIF: {'正' if dif > 0 else '负'}",
                "能量不一致，等待回归"
            ]
        )

    # ========================================================
    # 形态5: 归零轴反弹 ★★★☆☆
    # ========================================================

    def _detect_zero_axis_rebound(self,
                                  close: float,
                                  ema52: float,
                                  ema52_prev: float,
                                  hist: float,
                                  hist_prev: float,
                                  atr: float,
                                  volume: float,
                                  volume_avg: float) -> Optional[ZeroAxisPatternResult]:
        """
        归零轴反弹形态检测
        """
        ema_slope = self._ema52_slope(ema52, ema52_prev)
        if ema_slope < -0.05:
            return None

        price_near = self._price_near_zero_axis(close, ema52)
        if not price_near:
            return None

        if hist < 0:
            return None

        volume_shrink = volume < volume_avg * 0.8 if not pd.isna(volume_avg) else False

        confidence = 0.6
        conditions = ["价格回踩EMA52", "MACD柱在零轴上方"]

        if ema_slope > 0:
            confidence += 0.1
            conditions.append("EMA52向上(多头趋势)")

        if volume_shrink:
            confidence += 0.15
            conditions.append("缩量回踩(健康)")

        if hist > hist_prev:
            confidence += 0.1
            conditions.append("MACD柱递增")

        if confidence < 0.65:
            return None

        tp_sl = self._calculate_tp_sl(close, atr, 'LONG')

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.ZERO_AXIS_REBOUND,
            signal_type=ZeroAxisSignalType.BUY,
            confidence=min(confidence, 0.88),
            strength=3,
            description="归零轴反弹: 多头趋势中回踩EMA52，反弹信号",
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=abs(hist),
            ema52_slope=ema_slope,
            energy_score=abs(hist) * 6,
            conservation_score=0.75,
            trigger_conditions=conditions
        )

    # ========================================================
    # 形态6: 归零轴反抽 ★★★☆☆
    # ========================================================

    def _detect_zero_axis_pullback(self,
                                   close: float,
                                   ema52: float,
                                   ema52_prev: float,
                                   hist: float,
                                   hist_prev: float,
                                   atr: float,
                                   volume: float,
                                   volume_avg: float) -> Optional[ZeroAxisPatternResult]:
        """
        归零轴反抽形态检测
        """
        ema_slope = self._ema52_slope(ema52, ema52_prev)
        if ema_slope > 0.05:
            return None

        price_near = self._price_near_zero_axis(close, ema52)
        if not price_near:
            return None

        if hist > 0:
            return None

        volume_shrink = volume < volume_avg * 0.8 if not pd.isna(volume_avg) else False

        confidence = 0.6
        conditions = ["价格反抽EMA52", "MACD柱在零轴下方"]

        if ema_slope < 0:
            confidence += 0.1
            conditions.append("EMA52向下(空头趋势)")

        if volume_shrink:
            confidence += 0.15
            conditions.append("反抽无量(弱势)")

        if hist < hist_prev:
            confidence += 0.1
            conditions.append("MACD柱递减")

        if confidence < 0.65:
            return None

        tp_sl = self._calculate_tp_sl(close, atr, 'SHORT')

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.ZERO_AXIS_PULLBACK,
            signal_type=ZeroAxisSignalType.SELL,
            confidence=min(confidence, 0.88),
            strength=3,
            description="归零轴反抽: 空头趋势中反抽EMA52，回落信号",
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=abs(hist),
            ema52_slope=ema_slope,
            energy_score=abs(hist) * 6,
            conservation_score=0.75,
            trigger_conditions=conditions
        )

    # ========================================================
    # 形态7: 零轴二次金叉 ★★★★★
    # ========================================================

    def _detect_double_golden_cross(self,
                                    close: float,
                                    ema52: float,
                                    dif: float,
                                    dea: float,
                                    hist: float,
                                    atr: float,
                                    history: List[Dict]) -> Optional[ZeroAxisPatternResult]:
        """
        零轴二次金叉形态检测
        """
        if pd.isna(hist):
            return None

        lookback = self.thresholds['double_gc_lookback']
        if len(history) < lookback:
            return None

        # 当前是否金叉或在金叉后多头状态
        if not (hist > 0 and dif > dea):
            return None

        # 寻找前一次金叉: hist由负转正
        first_cross = None
        for i in range(-1, -min(lookback, len(history)) - 1, -1):
            h = history[i]
            h_prev = history[i - 1] if i - 1 >= -len(history) else None
            if h_prev is None:
                continue
            if h.get('hist', 0) > 0 and h_prev.get('hist', 0) < 0:
                first_cross = h
                break

        if first_cross is None:
            return None

        # 要求第一次金叉在零轴附近
        first_hist_prev = history[-(abs(history.index(first_cross)) + 1)] if first_cross in history else None
        if first_hist_prev is None:
            # 简化: 检查第一次金叉点dif/dea是否靠近零轴
            if abs(first_cross.get('dif', 0)) > self.thresholds['macd_deviation']:
                return None
        else:
            if abs(first_hist_prev.get('hist', 0)) > self.thresholds['macd_deviation']:
                return None

        # 第二次金叉位置高于第一次
        if dif <= first_cross.get('dif', 0):
            return None

        confidence = 0.85
        tp_sl = self._calculate_tp_sl(close, atr, 'LONG')

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.DOUBLE_GOLDEN_CROSS,
            signal_type=ZeroAxisSignalType.STRONG_BUY,
            confidence=confidence,
            strength=5,
            description="零轴二次金叉: 第二次金叉高于第一次，主升浪启动信号",
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=0,
            energy_score=abs(hist) * 12,
            conservation_score=0.9,
            trigger_conditions=[
                "零轴附近出现第一次金叉",
                "回调后出现第二次金叉",
                f"第二次DIF({dif:.4f})高于第一次({first_cross.get('dif', 0):.4f})"
            ]
        )

    # ========================================================
    # 形态8: 零轴下金叉反弹 ★★★☆☆
    # ========================================================

    def _detect_below_zero_gc_rebound(self,
                                      close: float,
                                      ema52: float,
                                      dif: float,
                                      dea: float,
                                      hist: float,
                                      hist_prev: float,
                                      atr: float) -> Optional[ZeroAxisPatternResult]:
        """
        零轴下金叉反弹形态检测
        """
        if pd.isna(hist) or pd.isna(hist_prev):
            return None

        golden_cross = hist > 0 and hist_prev < 0
        if not golden_cross:
            return None

        # DIF/DEA均在零轴下方
        if not (dif < 0 and dea < 0):
            return None

        # 价格未站稳EMA52
        if close > ema52:
            return None

        confidence = 0.65
        if dif > dea:
            confidence += 0.05

        tp_sl = self._calculate_tp_sl(close, atr, 'LONG')

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.BELOW_ZERO_GC_REBOUND,
            signal_type=ZeroAxisSignalType.WEAK_BUY,
            confidence=confidence,
            strength=3,
            description="零轴下金叉反弹: 仅为反弹，不可恋战",
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=0,
            energy_score=abs(hist) * 5,
            conservation_score=0.6,
            trigger_conditions=[
                "DIF/DEA均在零轴下方",
                "发生金叉",
                "价格未站稳EMA52"
            ]
        )

    # ========================================================
    # 形态9: 零轴上死叉回踩 ★★★☆☆
    # ========================================================

    def _detect_above_zero_dc_pullback(self,
                                       close: float,
                                       ema52: float,
                                       dif: float,
                                       dea: float,
                                       hist: float,
                                       hist_prev: float,
                                       atr: float) -> Optional[ZeroAxisPatternResult]:
        """
        零轴上死叉回踩形态检测
        """
        if pd.isna(hist) or pd.isna(hist_prev):
            return None

        death_cross = hist < 0 and hist_prev > 0
        if not death_cross:
            return None

        # DIF/DEA均在零轴上方
        if not (dif > 0 and dea > 0):
            return None

        # 价格未跌破EMA52
        if close < ema52:
            return None

        confidence = 0.65
        if dif < dea:
            confidence += 0.05

        tp_sl = self._calculate_tp_sl(close, atr, 'SHORT')

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.ABOVE_ZERO_DC_PULLBACK,
            signal_type=ZeroAxisSignalType.WEAK_SELL,
            confidence=confidence,
            strength=3,
            description="零轴上死叉回踩: 可能是主力洗盘，关注二次金叉",
            entry_price=close,
            stop_loss=tp_sl['stop'],
            take_profit_1=tp_sl['tp1'],
            take_profit_2=tp_sl['tp2'],
            take_profit_3=tp_sl['tp3'],
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=0,
            energy_score=abs(hist) * 5,
            conservation_score=0.6,
            trigger_conditions=[
                "DIF/DEA均在零轴上方",
                "发生死叉",
                "价格未跌破EMA52"
            ]
        )

    # ========================================================
    # 形态10: 零轴能量衰竭 ★★☆☆☆
    # ========================================================

    def _detect_zero_axis_exhaustion(self,
                                     close: float,
                                     ema52: float,
                                     dif: float,
                                     dea: float,
                                     hist: float,
                                     history: List[Dict]) -> Optional[ZeroAxisPatternResult]:
        """
        零轴能量衰竭形态检测
        """
        lookback = self.thresholds['exhaustion_lookback']
        if len(history) < lookback:
            return None

        recent = history[-lookback:]
        crosses = 0
        prev_sign = None
        for h in recent:
            h_hist = h.get('hist', 0)
            if pd.isna(h_hist):
                continue
            sign = 1 if h_hist > 0 else (-1 if h_hist < 0 else 0)
            if prev_sign is not None and sign != 0 and sign != prev_sign:
                crosses += 1
            if sign != 0:
                prev_sign = sign

        if crosses < self.thresholds['exhaustion_crosses']:
            return None

        # 柱高度逐渐降低
        hist_values = [abs(h.get('hist', 0)) for h in recent if not pd.isna(h.get('hist', 0))]
        if len(hist_values) < 3:
            return None

        decreasing = hist_values[-1] < np.mean(hist_values[:-1])
        if not decreasing:
            return None

        confidence = 0.55 + min(crosses - 3, 3) * 0.03

        return ZeroAxisPatternResult(
            pattern=ZeroAxisPattern.ZERO_AXIS_ENERGY_EXHAUSTION,
            signal_type=ZeroAxisSignalType.HOLD,
            confidence=min(confidence, 0.75),
            strength=2,
            description=f"零轴能量衰竭: 近{lookback}根K线穿越零轴{crosses}次，等待方向明确",
            entry_price=close,
            stop_loss=close,
            take_profit_1=close,
            take_profit_2=close,
            take_profit_3=close,
            zero_axis_distance=abs(close - ema52) / ema52 if ema52 else 0,
            macd_zero_distance=max(abs(dif), abs(dea)),
            ema52_slope=0,
            energy_score=abs(hist) * 2,
            conservation_score=0.4,
            trigger_conditions=[
                f"近{lookback}根K线MACD柱穿越零轴{crosses}次",
                "柱高度逐渐降低",
                "价格波动收窄，能量耗尽"
            ]
        )


# ============================================================
# 信号聚合与冲突处理
# ============================================================

def aggregate_signals(results: List[ZeroAxisPatternResult],
                      min_strength: int = 3,
                      allow_conflicting: bool = False) -> Dict:
    """
    对多个形态信号进行聚合，解决冲突

    规则:
    1. 优先取星级最高的信号
    2. 同星级时，取置信度最高的信号
    3. 默认过滤掉买卖冲突的弱势信号
    """
    if not results:
        return {
            'signal': 'NO_SIGNAL',
            'direction': 'NONE',
            'confidence': 0.0,
            'strength': 0,
            'patterns': []
        }

    filtered = [r for r in results if r.strength >= min_strength]
    if not filtered:
        filtered = results

    buys = [r for r in filtered if 'BUY' in r.signal_type.name]
    sells = [r for r in filtered if 'SELL' in r.signal_type.name]

    if buys and sells and not allow_conflicting:
        best_buy = max(buys, key=lambda x: (x.strength, x.confidence))
        best_sell = max(sells, key=lambda x: (x.strength, x.confidence))

        if best_buy.strength > best_sell.strength:
            chosen = best_buy
        elif best_sell.strength > best_buy.strength:
            chosen = best_sell
        else:
            chosen = best_buy if best_buy.confidence >= best_sell.confidence else best_sell
    elif buys:
        chosen = max(buys, key=lambda x: (x.strength, x.confidence))
    elif sells:
        chosen = max(sells, key=lambda x: (x.strength, x.confidence))
    else:
        chosen = filtered[0]

    direction = 'LONG' if 'BUY' in chosen.signal_type.name else \
                'SHORT' if 'SELL' in chosen.signal_type.name else 'NONE'

    return {
        'signal': chosen.signal_type.value,
        'direction': direction,
        'confidence': chosen.confidence,
        'strength': chosen.strength,
        'patterns': [r.to_dict() for r in filtered],
        'chosen_pattern': chosen.to_dict()
    }


if __name__ == '__main__':
    # 简单冒烟测试
    logging.basicConfig(level=logging.INFO)
    engine = ZeroAxisPatternEngine()

    # 构造一根零轴金叉K线
    result = engine.detect_all_patterns(
        close=105.0, high=106.0, low=104.0,
        ema52=103.0, ema52_prev=102.9,
        dif=0.05, dea=0.02, hist=0.06, hist_prev=-0.03,
        atr=1.5, volume=1200, volume_avg=1000,
        history=[]
    )

    print(f"检测到 {len(result)} 个形态")
    for r in result:
        print(r.to_dict())
