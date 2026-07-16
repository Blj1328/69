"""Risk / cost model. apply_cost must round-trip ~0.31%."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float,
                 cfg: RiskConfig) -> float:
    """Stop loss price. long: entry - k*ATR ; short: entry + k*ATR."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float,
                        cfg: RiskConfig) -> float:
    """Take profit price. long: entry + k*ATR ; short: entry - k*ATR."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee depending on whether we are buying or selling.

    buying = (side == 1) == is_entry
        entry long  (side=1, is_entry=True)  -> buy  -> price*(1+slip)*(1+fee)
        entry short (side=-1,is_entry=True)  -> sell -> price*(1-slip)*(1-fee)
        exit  long  (side=1, is_entry=False) -> sell -> price*(1-slip)*(1-fee)
        exit  short (side=-1,is_entry=False) -> buy  -> price*(1+slip)*(1+fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
