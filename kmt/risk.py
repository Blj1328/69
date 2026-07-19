"""Risk model: stop-loss, take-profit, transaction-cost aware price transforms.

apply_cost round-trip ≈ 0.31% (slippage 0.08% + fee 0.075% per side).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075     # 0.075% per side (BNB-discount futures taker)
    slippage: float = 0.0008      # 0.08% per side


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Stop-loss price. side=+1 long (entry - 1.5*ATR); side=-1 short (entry + 1.5*ATR)."""
    if side == 1:
        return float(entry - cfg.stop_atr_mult * atr_value)
    return float(entry + cfg.stop_atr_mult * atr_value)


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Take-profit price. side=+1 long (entry + 3*ATR); side=-1 short (entry - 3*ATR)."""
    if side == 1:
        return float(entry + cfg.tp_atr_mult * atr_value)
    return float(entry - cfg.tp_atr_mult * atr_value)


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a fill price.

    buying = (side == 1) == is_entry
      - long entry  : buy  -> pay more  -> price * (1+slip) * (1+fee)
      - long exit   : sell -> receive less -> price * (1-slip) * (1-fee)
      - short entry : sell (open short) -> receive less -> price * (1-slip) * (1-fee)
      - short exit  : buy (close short) -> pay more -> price * (1+slip) * (1+fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return float(price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate))
    return float(price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate))
