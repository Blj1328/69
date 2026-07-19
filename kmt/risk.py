"""kmt.risk: risk management with ATR-based stops, take-profits, and realistic costs."""
from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry, side, atr_value, cfg):
    """Long: entry - stop_atr_mult*ATR; Short: entry + stop_atr_mult*ATR."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry, side, atr_value, cfg):
    """Long: entry + tp_atr_mult*ATR; Short: entry - tp_atr_mult*ATR."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price, side, cfg, is_entry):
    """Apply slippage + fee.
    buying = (side==1) == is_entry
      buy  (long entry / short exit): price * (1+slip) * (1+fee)
      sell (long exit  / short entry): price * (1-slip) * (1-fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1 + cfg.slippage) * (1 + cfg.fee_rate)
    return price * (1 - cfg.slippage) * (1 - cfg.fee_rate)
