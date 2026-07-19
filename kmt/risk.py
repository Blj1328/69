"""kmt.risk — 风险/成本模型 (spec-compliant).

spec:
- RiskConfig: stop_atr_mult=1.5, tp_atr_mult=3.0, fee_rate=0.00075, slippage=0.0008
- compute_stop(entry, side, atr_value, cfg): 多头 entry-1.5ATR, 空头 entry+1.5ATR
- compute_take_profit: 多头 entry+3ATR, 空头 entry-3ATR
- apply_cost(price, side, cfg, is_entry):
    buying = (side==1) == is_entry
    买入 = price*(1+slip)*(1+fee);  卖出 = price*(1-slip)*(1-fee)
    round-trip ≈ 0.31%
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """多头 entry - 1.5*ATR; 空头 entry + 1.5*ATR."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """多头 entry + 3*ATR; 空头 entry - 3*ATR."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """应用滑点+手续费到成交价。

    buying = (side==1) == is_entry
      - 多头入场(side=1,is_entry=True): buying=True  ->  price*(1+slip)*(1+fee)
      - 多头出场(side=1,is_entry=False): buying=False ->  price*(1-slip)*(1-fee)
      - 空头入场(side=-1,is_entry=True): buying=False ->  price*(1-slip)*(1-fee)
      - 空头出场(side=-1,is_entry=False): buying=True  ->  price*(1+slip)*(1+fee)

    round-trip: 1 - (1-slip)*(1-fee) / ((1+slip)*(1+fee))
              ≈ 2*(slip+fee) = 2*(0.0008+0.00075) = 0.0031 = 0.31%
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
