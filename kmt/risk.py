"""Risk management: stops, take-profits, and transaction costs.

Spec:
- RiskConfig: stop_atr_mult=1.5, tp_atr_mult=3.0, fee_rate=0.00075, slippage=0.0008
- compute_stop(entry, side, atr, cfg): long=entry-1.5*ATR, short=entry+1.5*ATR
- compute_take_profit(entry, side, atr, cfg): long=entry+3*ATR, short=entry-3*ATR
- apply_cost(price, side, cfg, is_entry):
    buying = (side==1) == is_entry
    buy (side==1, is_entry=True or side==-1, is_entry=False): price*(1+slip)*(1+fee)
    sell (side==1, is_entry=False or side==-1, is_entry=True): price*(1-slip)*(1-fee)
  round-trip ≈ 0.31%
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RiskConfig:
    """Spec-compliant risk configuration."""
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Stop-loss price.

    side=+1 (long): entry - stop_atr_mult * ATR
    side=-1 (short): entry + stop_atr_mult * ATR
    """
    if side == 1:
        return float(entry - cfg.stop_atr_mult * atr_value)
    else:
        return float(entry + cfg.stop_atr_mult * atr_value)


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Take-profit price.

    side=+1 (long): entry + tp_atr_mult * ATR
    side=-1 (short): entry - tp_atr_mult * ATR
    """
    if side == 1:
        return float(entry + cfg.tp_atr_mult * atr_value)
    else:
        return float(entry - cfg.tp_atr_mult * atr_value)


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a fill price.

    buying = (side == 1) == is_entry
      - long entry (side=1, is_entry=True): buying -> pay more: price*(1+slip)*(1+fee)
      - long exit  (side=1, is_entry=False): selling -> receive less: price*(1-slip)*(1-fee)
      - short entry (side=-1, is_entry=True): selling (open short) -> receive less: price*(1-slip)*(1-fee)
      - short exit  (side=-1, is_entry=False): buying (cover short) -> pay more: price*(1+slip)*(1+fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return float(price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate))
    else:
        return float(price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate))
