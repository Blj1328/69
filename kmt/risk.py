"""Risk management: stops, take-profit, transaction costs."""
from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Stop loss price. side=1 long, side=-1 short."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Take profit price. side=1 long, side=-1 short."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage+fee based on direction.

    buying = (side==1) == is_entry
      long entry:  side=1,  is_entry=True  -> buying=True  (buy to open)
      long exit:   side=1,  is_entry=False -> buying=False (sell to close)
      short entry: side=-1, is_entry=True  -> buying=False (sell to open short)
      short exit:  side=-1, is_entry=False -> buying=True  (buy to close short)
    buy price  = price * (1+slip) * (1+fee)
    sell price = price * (1-slip) * (1-fee)
    Round-trip with slip=0.0008, fee=0.00075 ≈ 0.31%.
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
