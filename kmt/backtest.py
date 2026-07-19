"""walk-forward 回测引擎.
- pending_signal 机制: 信号bar i 收盘挂单 -> bar i+1 开盘成交, 防前视.
- exit_mode: atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry.
- 空头无固定止盈 (tp=-np.inf), 否则 open<=inf 永真 -> 入场即离场.
- 出场 apply_cost 传 position["side"] (不取反).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"   # atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry
    risk: RiskConfig = field(default_factory=RiskConfig)
    initial_capital: float = 100_000.0
    position_size_pct: float = 0.95


def _kinetic_floor(df: pd.DataFrame, side: int) -> pd.Series:
    """ATR-rolling 动能底线 (基线实现).
       多头 = (close - 1.0*atr) 滚动5根最低, 滞后1根; 空头反之.
    """
    if side == 1:
        floor = (df["close"] - df["atr"]).rolling(5, min_periods=1).min().shift(1)
    else:
        floor = (df["close"] + df["atr"]).rolling(5, min_periods=1).max().shift(1)
    return floor


def run_backtest(df: pd.DataFrame, cfg: BacktestConfig) -> dict:
    """df 需含 signal/atr/close/high/low/open/ema52 等列."""
    n = len(df)
    if n < 30:
        return {"trades": [], "equity_curve": [cfg.initial_capital], "net_pct": 0.0, "n_trades": 0}

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    ema52 = df["ema52"].values if "ema52" in df.columns else closes
    signals = df["signal"].values

    pos = None
    trades: List[dict] = []
    pending = None  # (side, source_idx)

    kinetic_floor_long = _kinetic_floor(df, 1).values if cfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive") else None
    kinetic_floor_short = _kinetic_floor(df, -1).values if cfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive") else None

    for i in range(n):
        # 1) 检查 pending 挂单 -> bar i 开盘成交
        if pending is not None and pos is None:
            side, _src = pending
            entry_raw = opens[i]
            atr_val = atrs[i] if not np.isnan(atrs[i]) else 0.0
            if atr_val <= 0:
                atr_val = 0.01 * entry_raw
            entry_price = apply_cost(entry_raw, side, cfg.risk, is_entry=True)
            stop = compute_stop(entry_raw, side, atr_val, cfg.risk)
            if cfg.exit_mode == "atr_spec":
                tp = compute_take_profit(entry_raw, side, atr_val, cfg.risk)
            else:
                # 空头无固定止盈 (关键: 不能用 +inf, 否则 open<=inf 永真)
                tp = -np.inf if side == -1 else np.inf
            pos = {
                "side": side,
                "entry_bar": i,
                "entry_price": entry_price,
                "entry_raw": entry_raw,
                "stop": stop,
                "tp": tp,
                "atr_at_entry": atr_val,
                "max_favor": entry_raw if side == 1 else entry_raw,
            }
            pending = None

        # 2) 出场检查 (基于当前bar high/low)
        if pos is not None:
            side = pos["side"]
            # 更新动能底线
            if cfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive"):
                if side == 1 and kinetic_floor_long is not None:
                    new_floor = kinetic_floor_long[i]
                    if not np.isnan(new_floor) and new_floor > pos["stop"]:
                        pos["stop"] = new_floor
                if side == -1 and kinetic_floor_short is not None:
                    new_floor = kinetic_floor_short[i]
                    if not np.isnan(new_floor) and (pos["stop"] <= 0 or new_floor < pos["stop"]):
                        pos["stop"] = new_floor
            # ATR 兜底 (kinetic_atr / adaptive / asymmetry)
            if cfg.exit_mode in ("kinetic_atr", "adaptive", "asymmetry"):
                atr_val = atrs[i] if not np.isnan(atrs[i]) else pos["atr_at_entry"]
                fixed_stop = compute_stop(pos["entry_raw"], side, atr_val, cfg.risk)
                if side == 1:
                    pos["stop"] = max(pos["stop"], fixed_stop)
                else:
                    pos["stop"] = min(pos["stop"] if pos["stop"] > 0 else fixed_stop, fixed_stop)

            # 检查出场 (关键: 当 stop 被 ratchet 到 bar 开盘之外时, 用 open 成交, 不能用不可能触及的 stop 价)
            exit_price = None
            if side == 1:
                # 多头: 若 open 已 <= stop, 用 open (gap down 触发 stop); 否则用 stop
                if opens[i] <= pos["stop"]:
                    exit_price = opens[i]
                elif lows[i] <= pos["stop"]:
                    exit_price = pos["stop"]
                elif pos["tp"] != np.inf and highs[i] >= pos["tp"]:
                    # tp 同理: 若 open 已 >= tp, 用 open
                    exit_price = opens[i] if opens[i] >= pos["tp"] else pos["tp"]
            else:
                # 空头: 若 open 已 >= stop, 用 open (gap up 触发 stop); 否则用 stop
                if opens[i] >= pos["stop"]:
                    exit_price = opens[i]
                elif highs[i] >= pos["stop"]:
                    exit_price = pos["stop"]
                elif pos["tp"] != -np.inf and lows[i] <= pos["tp"]:
                    exit_price = opens[i] if opens[i] <= pos["tp"] else pos["tp"]

            if exit_price is not None:
                exit_costed = apply_cost(exit_price, side, cfg.risk, is_entry=False)
                # 注意: 出场不取反, 用 position["side"]
                if side == 1:
                    pnl_pct = (exit_costed - pos["entry_price"]) / pos["entry_price"]
                else:
                    pnl_pct = (pos["entry_price"] - exit_costed) / pos["entry_price"]
                trades.append({
                    "side": side,
                    "entry_bar": pos["entry_bar"],
                    "exit_bar": i,
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_costed,
                    "pnl_pct": pnl_pct,
                    "hold_bars": i - pos["entry_bar"],
                })
                pos = None

        # 3) 入场信号 (bar i 收盘 -> 挂单, 下根开盘成交)
        if pos is None and pending is None:
            sig = signals[i]
            if sig != 0:
                pending = (int(sig), i)

    # 强制平仓
    if pos is not None:
        side = pos["side"]
        exit_raw = closes[-1]
        exit_costed = apply_cost(exit_raw, side, cfg.risk, is_entry=False)
        if side == 1:
            pnl_pct = (exit_costed - pos["entry_price"]) / pos["entry_price"]
        else:
            pnl_pct = (pos["entry_price"] - exit_costed) / pos["entry_price"]
        trades.append({
            "side": side,
            "entry_bar": pos["entry_bar"],
            "exit_bar": n - 1,
            "entry_price": pos["entry_price"],
            "exit_price": exit_costed,
            "pnl_pct": pnl_pct,
            "hold_bars": n - 1 - pos["entry_bar"],
        })
        pos = None

    # 复利净值
    equity = cfg.initial_capital
    curve = [equity]
    for t in trades:
        equity *= (1.0 + t["pnl_pct"] * cfg.position_size_pct)
        curve.append(equity)

    net_pct = (equity / cfg.initial_capital - 1.0) * 100.0

    # sharpe (per-trade based, 简化)
    if trades:
        pnls = np.array([t["pnl_pct"] for t in trades])
        if pnls.std() > 0:
            sharpe = pnls.mean() / pnls.std() * np.sqrt(len(pnls))
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    wins = sum(1 for t in trades if t["pnl_pct"] > 0)
    return {
        "trades": trades,
        "equity_curve": curve,
        "net_pct": net_pct,
        "sharpe": sharpe,
        "n_trades": len(trades),
        "win_rate": wins / len(trades) if trades else 0.0,
    }
