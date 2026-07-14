"""风控模块: 仓位管理 + 动能底线/ATR 止损 + 盈亏比/跟踪止盈。

严格依据"单笔风险占账户权益比例"模型计算仓位, 止损优先采用动能底线
(宋健毅理论核心: 跌破上涨动能底线 = 趋势破坏, 立即离场)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class RiskConfig:
    risk_per_trade: float = 0.02
    max_positions: int = 3
    leverage: float = 1.0
    stop_loss_mode: str = "kinetic"   # kinetic / atr / pct
    atr_period: int = 14
    atr_mult: float = 2.0
    fixed_pct: float = 0.03
    take_profit_mode: str = "risk_reward"  # risk_reward / trailing
    risk_reward: float = 2.5
    allow_short: bool = True
    fee_rate: float = 0.0004
    slippage: float = 0.0005


def position_size(equity: float, entry_price: float, stop_price: float,
                  cfg: RiskConfig, leverage: Optional[float] = None) -> float:
    """按固定风险比例计算仓位 (以基础资产数量计)。

    risk_amount = equity * risk_per_trade
    quantity    = risk_amount / |entry - stop|   (止损每单位亏损)
    """
    lev = leverage if leverage is not None else cfg.leverage
    if entry_price <= 0 or stop_price <= 0:
        return 0.0
    per_unit_risk = abs(entry_price - stop_price)
    if per_unit_risk <= 0:
        return 0.0
    risk_amount = equity * cfg.risk_per_trade * lev
    qty = risk_amount / per_unit_risk
    # 限制总名义价值不超过权益*杠杆
    max_notional = equity * lev
    if qty * entry_price > max_notional:
        qty = max_notional / entry_price
    return float(qty)


def compute_stop(entry_price: float, side: int, row: pd.Series,
                 cfg: RiskConfig) -> float:
    """计算止损价。

    side: 1=多, -1=空
    优先级: kinetic (动能底线/警戒线) > atr > pct
    """
    if side == 1:
        # 多头止损: 动能底线 > ATR下方 > 固定百分比
        if cfg.stop_loss_mode == "kinetic":
            kb = row.get("kinetic_bottom_line")
            if pd.notna(kb) and kb > 0 and kb < entry_price:
                return float(kb) * 0.999  # 略下方容错
        if cfg.stop_loss_mode in ("kinetic", "atr"):
            a = row.get("atr")
            if pd.notna(a) and a > 0:
                return entry_price - cfg.atr_mult * float(a)
        return entry_price * (1 - cfg.fixed_pct)
    else:
        # 空头止损: 动能警戒线 < ATR上方 < 固定百分比
        if cfg.stop_loss_mode == "kinetic":
            kw = row.get("kinetic_warning_line")
            if pd.notna(kw) and kw > 0 and kw > entry_price:
                return float(kw) * 1.001
        if cfg.stop_loss_mode in ("kinetic", "atr"):
            a = row.get("atr")
            if pd.notna(a) and a > 0:
                return entry_price + cfg.atr_mult * float(a)
        return entry_price * (1 + cfg.fixed_pct)


def compute_take_profit(entry_price: float, stop_price: float, side: int,
                        cfg: RiskConfig) -> float:
    """按盈亏比计算止盈价。"""
    risk = abs(entry_price - stop_price)
    if risk <= 0:
        return entry_price
    if side == 1:
        return entry_price + cfg.risk_reward * risk
    else:
        return entry_price - cfg.risk_reward * risk


def update_trailing_stop(stop_price: float, side: int, row: pd.Series,
                         cfg: RiskConfig) -> float:
    """动能底线跟踪止损: 持仓期间动能底线抬升则同步上移止损(多头)。"""
    if cfg.take_profit_mode != "trailing":
        return stop_price
    if side == 1:
        kb = row.get("kinetic_bottom_line")
        if pd.notna(kb) and kb > stop_price:
            return float(kb) * 0.999
    else:
        kw = row.get("kinetic_warning_line")
        if pd.notna(kw) and 0 < kw < stop_price:
            return float(kw) * 1.001
    return stop_price


def apply_cost(price: float, side: int, cfg: RiskConfig, is_entry: bool) -> float:
    """加入手续费与滑点后的成交价。"""
    slip = cfg.slippage
    fee = cfg.fee_rate
    if side == 1:
        fill = price * (1 + slip) if is_entry else price * (1 - slip)
    else:
        fill = price * (1 - slip) if is_entry else price * (1 + slip)
    return fill * (1 - fee)  # 简化: 手续费从成交价中扣除
