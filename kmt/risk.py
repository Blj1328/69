"""RiskConfig + spec 成本模型 (round-trip ≈ 0.31%)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075      # 单边费率 0.075%
    slippage: float = 0.0008       # 单边滑点 0.08%


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """多头 entry - 1.5*ATR, 空头 entry + 1.5*ATR."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """多头 entry + 3*ATR, 空头 entry - 3*ATR."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """成本模型.
       buying = (side==1)==is_entry
       买入价 = price × (1+slip) × (1+fee)   [买方付出更高]
       卖出价 = price × (1-slip) × (1-fee)   [卖方收到更低]
       round-trip ≈ 2*(slip+fee) ≈ 0.31%
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
