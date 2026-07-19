"""kmt.risk - 风险/成本模块。

包含:
  - RiskConfig: stop_atr_mult / tp_atr_mult / fee_rate / slippage
  - compute_stop / compute_take_profit
  - apply_cost: 应用滑点+手续费, round-trip ≈ 0.31%

逻辑 (spec):
  buying = (side==1) == is_entry
  买入价 = price × (1+slip) × (1+fee)
  卖出价 = price × (1-slip) × (1-fee)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """多头: entry - 1.5×ATR; 空头: entry + 1.5×ATR"""
    if side == 1:
        return float(entry - cfg.stop_atr_mult * atr_value)
    else:
        return float(entry + cfg.stop_atr_mult * atr_value)


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """多头: entry + 3×ATR; 空头: entry - 3×ATR"""
    if side == 1:
        return float(entry + cfg.tp_atr_mult * atr_value)
    else:
        return float(entry - cfg.tp_atr_mult * atr_value)


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """应用手续费+滑点。

    buying = (side==1) == is_entry
      - 多头入场 (side=1,is_entry=True)  -> buying=True  -> 买入价 (更高)
      - 空头入场 (side=-1,is_entry=True) -> buying=False -> 卖出价 (更低, 因开空是卖出)
      - 多头出场 (side=1,is_entry=False) -> buying=False -> 卖出价
      - 空头出场 (side=-1,is_entry=False)-> buying=True  -> 买入价 (平空需买回)
    买入价 = price × (1+slip) × (1+fee)
    卖出价 = price × (1-slip) × (1-fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return float(price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate))
    else:
        return float(price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate))
