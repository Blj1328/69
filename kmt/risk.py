"""Risk config + stop/TP/cost functions (spec-compliant).

Round-trip cost target: ~0.31% (fee 0.075% + slippage 0.08% each side, both sides).
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Stop loss: long = entry - 1.5*ATR, short = entry + 1.5*ATR."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """TP: long = entry + 3*ATR, short = entry - 3*ATR.
    Returns -inf for short if tp_atr_mult is inf (no TP for short)."""
    if side == 1:
        if np.isinf(cfg.tp_atr_mult):
            return np.inf
        return entry + cfg.tp_atr_mult * atr_value
    else:
        if np.isinf(cfg.tp_atr_mult):
            return -np.inf
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee.

    buying = (side == 1) == is_entry
        long entry  (side=1,  is_entry=True)  -> buying=True
        long exit   (side=1,  is_entry=False) -> buying=False (selling)
        short entry (side=-1, is_entry=True)   -> buying=False (selling to open short)
        short exit  (side=-1, is_entry=False)  -> buying=True (buying to close)

    buy  price = price * (1 + slip) * (1 + fee)
    sell price = price * (1 - slip) * (1 - fee)

    Round-trip (long): buy at p*(1+s)*(1+f), sell at p*(1-s)*(1-f)
        cost = 1 - (1-s)*(1-f) / ((1+s)*(1+f)) ~ s+f+sf+sf = 2*(s+f) (approx) for small s,f
        For s=0.0008, f=0.00075: 2*(0.0008+0.00075) ~ 0.0031 = 0.31%
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1 + cfg.slippage) * (1 + cfg.fee_rate)
    else:
        return price * (1 - cfg.slippage) * (1 - cfg.fee_rate)
