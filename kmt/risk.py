"""Risk management: stop/take-profit computation and realistic cost model.

apply_cost() implements a non-symmetric cost model where buying pays more
(price * (1+slip) * (1+fee)) and selling receives less (price * (1-slip) * (1-fee)).
Round-trip cost with default params ≈ 0.31% (matches Binance taker fees + slippage).
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class RiskConfig:
    # Stop / Take-profit multiples of ATR
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    # Trading costs (Binance taker fee ~0.075% + slippage ~0.08%)
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """ATR-based stop-loss.
    Long: entry - stop_atr_mult * ATR (below entry)
    Short: entry + stop_atr_mult * ATR (above entry)
    """
    if atr_value is None or np.isnan(atr_value) or atr_value <= 0:
        # Fallback: small fixed percentage stop
        return entry * (1 - cfg.stop_atr_mult * 0.01) if side == 1 else entry * (1 + cfg.stop_atr_mult * 0.01)
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    else:
        return entry + cfg.stop_atr_mult * atr_value


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """ATR-based take-profit.
    Long: entry + tp_atr_mult * ATR
    Short: entry - tp_atr_mult * ATR
    Note: For shorts the strategy may override this to -inf (no TP) at the backtest layer.
    """
    if atr_value is None or np.isnan(atr_value) or atr_value <= 0:
        return entry * (1 + cfg.tp_atr_mult * 0.01) if side == 1 else entry * (1 - cfg.tp_atr_mult * 0.01)
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    else:
        return entry - cfg.tp_atr_mult * atr_value


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a fill price.

    buying = (side == 1) == is_entry
      - Long entry  (side=1, is_entry=True):  buying=True  -> pay more:  price * (1+slip) * (1+fee)
      - Long exit   (side=1, is_entry=False): buying=False -> receive less: price * (1-slip) * (1-fee)
      - Short entry (side=-1, is_entry=True): buying=False -> short sale, receive less: price * (1-slip) * (1-fee)
      - Short exit  (side=-1, is_entry=False): buying=True -> buy back, pay more: price * (1+slip) * (1+fee)

    Round-trip with defaults = 2*(fee+slip) = 2*0.00155 = 0.31%.
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)
