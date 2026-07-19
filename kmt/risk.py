"""Risk configuration and trade cost/stop/tp math."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008

    def round_trip_cost(self) -> float:
        """Approximate round-trip cost fraction."""
        return 1.0 - (1.0 - self.slippage) * (1.0 - self.fee_rate) * (1.0 - self.slippage) * (1.0 - self.fee_rate)


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """ATR-based stop. side=1 long (entry-1.5ATR); side=-1 short (entry+1.5ATR)."""
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """ATR-based take profit. side=1 long (entry+3ATR); side=-1 short (entry-3ATR)."""
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a fill price.

    Buying = (side==1) == is_entry
      - Long entry (side=1, is_entry=True): buying -> pay more: price*(1+slip)*(1+fee)
      - Long exit  (side=1, is_entry=False): selling -> receive less: price*(1-slip)*(1-fee)
      - Short entry (side=-1, is_entry=True): selling (open short) -> price*(1-slip)*(1-fee)
      - Short exit  (side=-1, is_entry=False): buying (cover) -> price*(1+slip)*(1+fee)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
