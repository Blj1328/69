"""Risk config: stops, take-profit, and realistic cost model.

Spec:
  RiskConfig: stop_atr_mult=1.5, tp_atr_mult=3.0, fee_rate=0.00075, slippage=0.0008
  compute_stop: long  entry - 1.5*ATR ; short entry + 1.5*ATR
  compute_take_profit: long entry + 3*ATR ; short entry - 3*ATR
  apply_cost: round-trip ≈ 0.31% (buy: price*(1+slip)*(1+fee); sell: price*(1-slip)*(1-fee))
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075      # per side
    slippage: float = 0.0008       # per side


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """side = +1 (long) / -1 (short)."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """side = +1 (long) / -1 (short)."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a raw fill price.

    buying = (side == 1) == is_entry
      - long entry (side=1, is_entry=True): buy -> pay more   price * (1+slip) * (1+fee)
      - long exit  (side=1, is_entry=False): sell -> receive less price * (1-slip) * (1-fee)
      - short entry(side=-1,is_entry=True): sell short -> receive less price * (1-slip) * (1-fee)
      - short exit (side=-1,is_entry=False): buy back -> pay more  price * (1+slip) * (1+fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
