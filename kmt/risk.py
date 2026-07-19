"""Risk management: stops, take-profits, and realistic transaction cost model.

apply_cost round-trip (buy+sell) should equal ~0.31% with default cfg:
    buy  = price * (1+0.0008) * (1+0.00075) = price * 1.0015506
    sell = price * (1-0.0008) * (1-0.00075) = price * 0.9984506
    rt   = 1 - (sell/buy) = 1 - 0.9984506/1.0015506 = 0.003094 = ~0.31%
"""

from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry, side, atr_value, cfg):
    """Stop-loss price.
    Long  -> entry - stop_atr_mult * ATR
    Short -> entry + stop_atr_mult * ATR
    """
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry, side, atr_value, cfg):
    """Take-profit price.
    Long  -> entry + tp_atr_mult * ATR
    Short -> entry - tp_atr_mult * ATR
    """
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price, side, cfg, is_entry):
    """Apply slippage + fee to a raw execution price.

    buying = (side==1) == is_entry
      - long entry  (side=1, is_entry=True)  -> buying -> pay more
      - short entry (side=-1,is_entry=True)  -> selling -> receive less
      - long exit   (side=1, is_entry=False) -> selling -> receive less
      - short exit  (side=-1,is_entry=False) -> buying  -> pay more
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
