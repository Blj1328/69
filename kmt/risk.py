"""
kmt/risk.py
宋健毅 K线动能理论 - 风险/成本层
spec-compliant:
- RiskConfig: stop_atr_mult=1.5, tp_atr_mult=3.0, fee_rate=0.00075, slippage=0.0008
- compute_stop: 多头 entry-1.5ATR / 空头 entry+1.5ATR
- compute_take_profit: 多头 entry+3ATR / 空头 entry-3ATR
- apply_cost: round-trip≈0.31%
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075       # 单边手续费
    slippage: float = 0.0008        # 单边滑点


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """
    side=1 多头: entry - 1.5*ATR
    side=-1 空头: entry + 1.5*ATR
    """
    if atr_value is None or atr_value <= 0 or np.isnan(atr_value):
        # 无ATR兜底: 用极小止损
        return entry * (0.99 if side == 1 else 1.01)
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """
    side=1 多头: entry + 3*ATR
    side=-1 空头: entry - 3*ATR
    """
    if atr_value is None or atr_value <= 0 or np.isnan(atr_value):
        return entry * (1.03 if side == 1 else 0.97)
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """
    成本/滑点应用.
    buying = (side==1) == is_entry
        - 多头入场(side=1,is_entry=True): buying=True  -> 买入: price*(1+slip)*(1+fee)
        - 多头出场(side=1,is_entry=False): buying=False -> 卖出: price*(1-slip)*(1-fee)
        - 空头入场(side=-1,is_entry=True): buying=False -> 卖出(开空): price*(1-slip)*(1-fee)
        - 空头出场(side=-1,is_entry=False): buying=True  -> 买入(平空): price*(1+slip)*(1+fee)
    round-trip (多空对称):
        buy@P -> P*(1+slip)*(1+fee); sell@P -> P*(1-slip)*(1-fee)
        diff/P ≈ 2*slip + 2*fee = 2*0.0008 + 2*0.00075 = 0.0031 = 0.31%
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
