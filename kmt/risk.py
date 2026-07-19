"""Risk management: stops, take profits, transaction costs.

成本模型 round-trip ≈ 0.31%
- fee_rate = 0.00075 (单边0.075%)
- slippage = 0.0008 (单边0.08%)
- apply_cost: 对成交价应用滑点+手续费
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5    # 止损 = entry ± 1.5*ATR
    tp_atr_mult: float = 3.0      # 止盈 = entry ± 3*ATR
    fee_rate: float = 0.00075     # 0.075% 单边手续费
    slippage: float = 0.0008      # 0.08% 单边滑点


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """止损价. side=1多头: entry - 1.5*ATR; side=-1空头: entry + 1.5*ATR."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """止盈价. 多头: entry + 3*ATR; 空头: entry - 3*ATR."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """对成交价应用滑点+手续费, 返回实际成本价.

    buying = (side==1) == is_entry  → 多头入场/空头出场时为买方(多付)
    买入价 = price × (1+slip) × (1+fee)
    卖出价 = price × (1-slip) × (1-fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1 + cfg.slippage) * (1 + cfg.fee_rate)
    else:
        return price * (1 - cfg.slippage) * (1 - cfg.fee_rate)
