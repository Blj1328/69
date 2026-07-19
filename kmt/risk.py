"""Risk: stop, take-profit, and apply_cost with realistic fees + slippage."""
from dataclasses import dataclass
import math


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Stop-loss price. side=1 long -> entry - 1.5*ATR; side=-1 short -> entry + 1.5*ATR."""
    if atr_value is None or atr_value <= 0:
        atr_value = 0.0
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Take-profit price. Long: entry + 3*ATR; Short: entry - 3*ATR."""
    if atr_value is None or atr_value <= 0:
        atr_value = 0.0
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a raw execution price.

    buying = (side==1) == is_entry
      - long entry:   buy  -> price * (1+slip) * (1+fee)
      - long exit:    sell -> price * (1-slip) * (1-fee)
      - short entry:  sell -> price * (1-slip) * (1-fee)
      - short exit:   buy  -> price * (1+slip) * (1+fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
