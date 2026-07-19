"""Risk: stop / take-profit / cost application (spec-compliant)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Stop-loss price.

    side=+1 long: stop = entry - stop_atr_mult * ATR
    side=-1 short: stop = entry + stop_atr_mult * ATR
    """
    if atr_value is None or not np.isfinite(atr_value) or atr_value <= 0:
        return np.nan
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    elif side == -1:
        return entry + cfg.stop_atr_mult * atr_value
    raise ValueError(f"side must be +1 or -1, got {side}")


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """Take-profit price.

    side=+1 long: tp = entry + tp_atr_mult * ATR
    side=-1 short: tp = entry - tp_atr_mult * ATR  (SHORT HAS NO TP -> caller passes -inf)
    """
    if atr_value is None or not np.isfinite(atr_value) or atr_value <= 0:
        return np.nan
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    elif side == -1:
        return entry - cfg.tp_atr_mult * atr_value
    raise ValueError(f"side must be +1 or -1, got {side}")


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """Apply slippage + fee to a raw fill price.

    buying  = (side == 1) == is_entry
        entry long  -> buy  -> pay more
        exit  short -> buy  -> pay more
        entry short -> sell -> receive less
        exit  long  -> sell -> receive less
    buy price  = price * (1 + slippage) * (1 + fee_rate)
    sell price = price * (1 - slippage) * (1 - fee_rate)
    """
    buying = (side == 1) == is_entry
    if buying:
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)


if __name__ == "__main__":
    r = RiskConfig()
    e = apply_cost(100000.0, 1, r, is_entry=True)
    x = apply_cost(100000.0, 1, r, is_entry=False)
    print(f"entry={e:.4f} exit={x:.4f} rt={(e-x)/100000*100:.4f}%")
