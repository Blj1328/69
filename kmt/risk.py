"""Risk management: stops, take-profits, and realistic transaction costs.

apply_cost round-trip must be ~0.31% per the spec. Cost model:
  buying  -> price * (1+slip) * (1+fee)   (we pay more)
  selling -> price * (1-slip) * (1-fee)   (we receive less)
Round-trip on flat price = 1 - (1-slip)*(1-fee)^2*(1+slip) ... but the spec
uses the symmetric form: buy at p*(1+slip)*(1+fee), sell at p*(1-slip)*(1-fee).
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
    """Initial stop. side=+1 long -> stop below entry; side=-1 short -> stop above entry."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Initial take-profit. Long -> above entry; short -> below entry."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a raw fill price.

    buying = (side==1) == is_entry
      - long entry  (side=+1, is_entry=True)  -> buying -> price*(1+slip)*(1+fee)
      - long exit   (side=+1, is_entry=False) -> selling-> price*(1-slip)*(1-fee)
      - short entry (side=-1, is_entry=True)  -> selling-> price*(1-slip)*(1-fee)  (sell to open short)
      - short exit  (side=-1, is_entry=False) -> buying -> price*(1+slip)*(1+fee)  (buy to close short)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
