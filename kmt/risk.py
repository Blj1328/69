"""kmt.risk - 风险/成本模型 (spec-compliant)。

成本模型 round-trip ≈ 0.31%:
  - 单边滑点 0.0008 + 单边手续费 0.00075
  - 买入价 = raw * (1 + slip) * (1 + fee)
  - 卖出价 = raw * (1 - slip) * (1 - fee)
  - round-trip = 1 - (1-slip)*(1-fee)*(1-slip)*(1-fee)
               ≈ 2*(slip+fee) - (slip+fee)^2 ≈ 0.31%
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class RiskConfig:
    """风险与成本参数。"""
    # 止盈止损基于 ATR 的倍数
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    # 单边费率与滑点
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def compute_stop(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """计算止损价。
    side=1 多头: entry - stop_atr_mult * ATR
    side=-1 空头: entry + stop_atr_mult * ATR
    """
    if side == 1:
        return entry - cfg.stop_atr_mult * atr_value
    elif side == -1:
        return entry + cfg.stop_atr_mult * atr_value
    else:
        raise ValueError(f"side 必须为 1 或 -1, 收到 {side}")


def compute_take_profit(entry: float, side: int, atr_value: float, cfg: RiskConfig) -> float:
    """计算止盈价。
    side=1 多头: entry + tp_atr_mult * ATR
    side=-1 空头: entry - tp_atr_mult * ATR
    """
    if side == 1:
        return entry + cfg.tp_atr_mult * atr_value
    elif side == -1:
        return entry - cfg.tp_atr_mult * atr_value
    else:
        raise ValueError(f"side 必须为 1 或 -1, 收到 {side}")


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """对成交价施加滑点 + 手续费。

    买入动作 buying = (side == 1) == is_entry
      - 多头入场(side=1,is_entry=True) → 买入 → 价格上浮
      - 多头出场(side=1,is_entry=False) → 卖出 → 价格下浮
      - 空头入场(side=-1,is_entry=True) → 卖出开仓 → 价格下浮
      - 空头出场(side=-1,is_entry=False) → 买入平仓 → 价格上浮
    """
    buying = (side == 1) == is_entry
    if buying:
        # 买入: 支付更高价格
        return price * (1.0 + cfg.slippage) * (1.0 + cfg.fee_rate)
    else:
        # 卖出: 收到更低价格
        return price * (1.0 - cfg.slippage) * (1.0 - cfg.fee_rate)


if __name__ == "__main__":
    r = RiskConfig()
    e = apply_cost(100000.0, 1, r, is_entry=True)
    x = apply_cost(100000.0, 1, r, is_entry=False)
    print(f"entry={e:.6f} exit={x:.6f} rt={(e-x)/100000*100:.4f}%")
