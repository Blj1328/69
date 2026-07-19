"""KMT risk management: stops, take-profits, transaction costs.

apply_cost round-trip ≈ 0.31% by spec (fee=0.00075, slip=0.0008).
"""
from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry, side, atr_value, cfg):
    """Stop-loss price. side=1 long, side=-1 short."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry, side, atr_value, cfg):
    """Take-profit price. side=1 long, side=-1 short."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price, side, cfg, is_entry):
    """Apply slippage and fee to a fill price.

    buying = (side==1) == is_entry
      long entry  -> buying True  -> pay more
      long exit   -> buying False -> receive less
      short entry -> buying False -> receive less (sell to open)
      short exit  -> buying True  -> pay more (buy to close)
    """
    buying = (side == 1) == bool(is_entry)
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
