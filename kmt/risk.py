"""Risk module: stop, take-profit, and realistic transaction cost.

apply_cost round-trip must be ~0.31% (fee 0.075% + slippage 0.08% on each side).
Cost model:
- buy  (pay):  price * (1 + slip) * (1 + fee)
- sell (recv): price * (1 - slip) * (1 - fee)
- buying = (side == 1) == is_entry  -> True for long-entry and short-exit
"""
from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Initial stop. Long: entry - mult*ATR. Short: entry + mult*ATR."""
    mult = cfg.stop_atr_mult
    if side == 1:
        return entry - mult * atr_value
    else:
        return entry + mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Take profit. Long: entry + mult*ATR. Short: entry - mult*ATR."""
    mult = cfg.tp_atr_mult
    if side == 1:
        return entry + mult * atr_value
    else:
        return entry - mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a raw fill price.

    side=1 long, side=-1 short.
    buying is True when (side==1)==is_entry, i.e. long-entry or short-exit (paying).
    """
    slip = cfg.slippage
    fee = cfg.fee_rate
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + slip) * (1.0 + fee)
    else:
        return price * (1.0 - slip) * (1.0 - fee)
