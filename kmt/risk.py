"""Risk management: stop/take-profit/cost model.

apply_cost round-trip ≈ 0.31%:
    单边 fee=0.00075 slip=0.0008
    买入: price*(1+slip)*(1+fee)
    卖出: price*(1-slip)*(1-fee)
    round-trip = 1 - (1-slip)*(1-fee) / [(1+slip)*(1+fee)]
               = 1 - (0.9992*0.99925)/(1.0008*1.00075)
               ≈ 1 - 0.99845071/1.00155060
               ≈ 0.003096 ≈ 0.31%

buying = (side==1) == is_entry
    side=1(多) is_entry=True  -> buying=True  -> price*(1+slip)*(1+fee)
    side=1(多) is_entry=False -> buying=False -> price*(1-slip)*(1-fee) (卖出平多)
    side=-1(空) is_entry=True -> buying=False -> price*(1-slip)*(1-fee) (卖出开空)
    side=-1(空) is_entry=False-> buying=True  -> price*(1+slip)*(1+fee) (买入平空)
"""

import numpy as np

from .config import RiskConfig


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """止损价: 多头 entry - 1.5*ATR, 空头 entry + 1.5*ATR。"""
    if atr_value is None or atr_value != atr_value:  # NaN check
        atr_value = 0.0
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """止盈价: 多头 entry + 3*ATR, 空头 entry - 3*ATR。
    注意: 出场模块中空头无固定止盈用 -inf 表示(由 backtest 控制)。
    """
    if atr_value is None or atr_value != atr_value:
        atr_value = 0.0
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """按方向与开/平仓方向施加手续费+滑点。"""
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
