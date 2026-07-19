"""Risk management: stop, take profit, transaction costs."""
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
    """Apply slippage + fee. buying = (side==1) == is_entry.
    Buy (we pay more): price * (1+slip) * (1+fee)
    Sell (we receive less): price * (1-slip) * (1-fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1 + cfg.slippage) * (1 + cfg.fee_rate)
    else:
        return price * (1 - cfg.slippage) * (1 - cfg.fee_rate)
