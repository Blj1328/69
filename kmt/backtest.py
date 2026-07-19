"""
kmt/backtest.py
宋健毅 K线动能理论 - 回测层
spec-compliant:
- pending_signal: 信号bar i 收盘挂单 -> bar i+1 开盘成交 (防前视)
- exit_mode: atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry
- 空头无止盈 tp=-np.inf (关键: 用+inf会open<=inf永真->入场即离场)
- 出场 apply_cost 传 position["side"] 不取反
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"     # atr_spec/kinetic_trail/kinetic_atr/adaptive/asymmetry
    initial_capital: float = 100_000.0
    position_size_pct: float = 0.95      # 单笔仓位占资金比例
    allow_short: bool = True
    max_hold_bars: int = 200


# ---------------------------------------------------------------------------
# 单标的回测
# ---------------------------------------------------------------------------
def backtest(
    df: pd.DataFrame,
    risk_cfg: RiskConfig,
    bt_cfg: BacktestConfig,
    signal_col: str = "signal_lenient",
) -> dict:
    """
    单标的回测. df 需含 open/high/low/close/atr/ema52/dif/hist 列 + 信号列.
    返回 trades, equity_curve, stats.

    防前视:
    - 信号在 bar i 收盘生成, bar i+1 开盘成交 (pending_signal 机制)
    - 大级别共振已由 signals._concordance_aligned 处理(只用已收盘K线)
    """
    df = df.copy()
    df = df.dropna(subset=["open", "high", "low", "close", "atr"])
    if len(df) < 50:
        return _empty_result()

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    ema52 = df["ema52"].values if "ema52" in df else None
    hists = df["hist"].values if "hist" in df else None
    idx = df.index

    sig = df[signal_col].values if signal_col in df else np.zeros(len(df))

    capital = bt_cfg.initial_capital
    initial = capital
    position: Optional[dict] = None
    pending_signal: int = 0  # 上一根收盘发出的信号, 下一根开盘成交

    trades: list[dict] = []
    equity = np.zeros(len(df))

    for i in range(len(df)):
        # ----- 开盘 -----
        # 若有pending signal且无仓位 -> 入场
        if pending_signal != 0 and position is None:
            entry_raw = opens[i]
            atr_at_entry = atrs[i] if not np.isnan(atrs[i]) else 0.0
            side = pending_signal
            entry_price = apply_cost(entry_raw, side, risk_cfg, is_entry=True)
            stop = compute_stop(entry_raw, side, atr_at_entry, risk_cfg)
            # 止盈: 空头无止盈(关键! 用-np.inf而非+inf)
            if side == 1:
                tp = compute_take_profit(entry_raw, side, atr_at_entry, risk_cfg)
            else:
                tp = -np.inf  # 空头无止盈, 让动能底线决定
            qty = (capital * bt_cfg.position_size_pct) / entry_price
            position = {
                "side": side,
                "entry_price": entry_price,
                "entry_raw": entry_raw,
                "stop": stop,
                "take_profit": tp,
                "qty": qty,
                "entry_idx": i,
                "entry_time": idx[i],
                "peak_favor": entry_raw,  # 多头peak high / 空头peak low
                "atr_at_entry": atr_at_entry,
            }
            pending_signal = 0

        # ----- bar内检查出场(若持仓) -----
        if position is not None:
            exit_price = None
            exit_reason = None
            side = position["side"]
            cur_stop = position["stop"]
            cur_tp = position["take_profit"]

            # 更新动能底线移动止损(仅 kinetic_trail / kinetic_3k / kinetic_atr / adaptive / asymmetry)
            if bt_cfg.exit_mode in ("kinetic_trail", "kinetic_3k", "kinetic_atr", "adaptive", "asymmetry"):
                # 动能底线: 多头 = max(EMA52 - 0.5*ATR, 之前止损); 空头 = min(EMA52 + 0.5*ATR, 之前止损)
                if bt_cfg.exit_mode == "kinetic_trail" and ema52 is not None and not np.isnan(ema52[i]) and not np.isnan(atrs[i]):
                    if side == 1:
                        new_stop = max(cur_stop, ema52[i] - 0.5 * atrs[i])
                        position["stop"] = new_stop
                        cur_stop = new_stop
                    else:
                        new_stop = min(cur_stop, ema52[i] + 0.5 * atrs[i])
                        position["stop"] = new_stop
                        cur_stop = new_stop

                # kinetic_3k: 真正的"3号K线动能底线" (宋健毅理论本意)
                # 多头0号K线 = high[i] < high[i-1] (高点未创新高 -> 上涨动能衰竭)
                # 空头0号K线 = low[i] > low[i-1]  (低点未创新低 -> 下跌动能衰竭)
                # 3号K线 = 0号K线往前数第3根 (index i-3)
                # 多头动能底线 = 3号K线的最低价 (low[i-3])
                # 空头动能警戒线 = 3号K线的最高价 (high[i-3])
                # 底线只朝有利方向移动 (惰性)
                if bt_cfg.exit_mode == "kinetic_3k" and i >= 4:
                    if side == 1 and highs[i] < highs[i - 1]:
                        # 多头0号K线出现, 用3号K线最低价更新底线
                        kinetic_floor = lows[i - 3]
                        if not np.isnan(kinetic_floor) and kinetic_floor > cur_stop:
                            position["stop"] = kinetic_floor
                            cur_stop = kinetic_floor
                    elif side == -1 and lows[i] > lows[i - 1]:
                        # 空头0号K线出现, 用3号K线最高价更新顶线
                        kinetic_ceil = highs[i - 3]
                        if not np.isnan(kinetic_ceil) and kinetic_ceil < cur_stop:
                            position["stop"] = kinetic_ceil
                            cur_stop = kinetic_ceil

            # adaptive: ATR兜底(但要求不低于初始止损)
            if bt_cfg.exit_mode == "adaptive" and not np.isnan(atrs[i]):
                init_stop = compute_stop(position["entry_raw"], side, position["atr_at_entry"], risk_cfg)
                atr_stop = (position["entry_raw"] - 1.5 * atrs[i]) if side == 1 else (position["entry_raw"] + 1.5 * atrs[i])
                if side == 1:
                    cur_stop = max(cur_stop, max(init_stop, atr_stop))
                else:
                    cur_stop = min(cur_stop, min(init_stop, atr_stop))
                position["stop"] = cur_stop

            # asymmetry: 多头用kinetic底线, 空头用atr_spec(1.5ATR)
            if bt_cfg.exit_mode == "asymmetry":
                if side == -1 and not np.isnan(atrs[i]):
                    atr_stop = position["entry_raw"] + 1.5 * atrs[i]
                    cur_stop = min(cur_stop, atr_stop)
                    position["stop"] = cur_stop

            # 止损触发(用bar内极值)
            if side == 1 and lows[i] <= cur_stop:
                exit_price = cur_stop
                exit_reason = "stop"
            elif side == -1 and highs[i] >= cur_stop:
                exit_price = cur_stop
                exit_reason = "stop"
            # 止盈触发(多头有止盈; 空头tp=-inf永不触发)
            elif side == 1 and cur_tp != np.inf and highs[i] >= cur_tp:
                exit_price = cur_tp
                exit_reason = "tp"
            elif side == -1 and cur_tp != -np.inf and lows[i] <= cur_tp:
                exit_price = cur_tp
                exit_reason = "tp"

            # 最大持仓周期
            if exit_price is None and (i - position["entry_idx"]) >= bt_cfg.max_hold_bars:
                exit_price = closes[i]
                exit_reason = "timeout"

            if exit_price is not None:
                exit_raw = exit_price
                exit_price_cost = apply_cost(exit_raw, side, risk_cfg, is_entry=False)
                # PnL
                if side == 1:
                    pnl = (exit_price_cost - position["entry_price"]) * position["qty"]
                else:
                    pnl = (position["entry_price"] - exit_price_cost) * position["qty"]
                capital += pnl
                trades.append({
                    "entry_time": position["entry_time"],
                    "exit_time": idx[i],
                    "side": side,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price_cost,
                    "qty": position["qty"],
                    "pnl": pnl,
                    "pnl_pct": pnl / (position["entry_price"] * position["qty"]) if position["qty"] > 0 else 0,
                    "reason": exit_reason,
                    "hold_bars": i - position["entry_idx"],
                })
                position = None

        # ----- 收盘: 生成新信号 -> pending -----
        if position is None and pending_signal == 0:
            # 同方向连续信号不重复入场; 反向信号触发
            if sig[i] != 0:
                pending_signal = int(sig[i])

        # ----- 估值 -----
        if position is not None:
            side = position["side"]
            if side == 1:
                unreal = (closes[i] - position["entry_price"]) * position["qty"]
            else:
                unreal = (position["entry_price"] - closes[i]) * position["qty"]
            equity[i] = capital + unreal
        else:
            equity[i] = capital

    # 收盘平仓
    if position is not None:
        i = len(df) - 1
        side = position["side"]
        exit_price_cost = apply_cost(closes[i], side, risk_cfg, is_entry=False)
        if side == 1:
            pnl = (exit_price_cost - position["entry_price"]) * position["qty"]
        else:
            pnl = (position["entry_price"] - exit_price_cost) * position["qty"]
        capital += pnl
        trades.append({
            "entry_time": position["entry_time"],
            "exit_time": idx[i],
            "side": side,
            "entry_price": position["entry_price"],
            "exit_price": exit_price_cost,
            "qty": position["qty"],
            "pnl": pnl,
            "pnl_pct": pnl / (position["entry_price"] * position["qty"]) if position["qty"] > 0 else 0,
            "reason": "eod",
            "hold_bars": i - position["entry_idx"],
        })
        equity[i] = capital

    equity_series = pd.Series(equity, index=idx, name="equity")
    stats = _compute_stats(equity_series, trades, initial)
    return {
        "trades": trades,
        "equity": equity_series,
        "stats": stats,
    }


def _compute_stats(equity: pd.Series, trades: list[dict], initial: float) -> dict:
    if len(equity) == 0:
        return {}
    ret = equity.pct_change().fillna(0)
    final = equity.iloc[-1]
    net = (final - initial) / initial
    # sharpe (年化, 假设4h bar)
    if ret.std() > 0:
        bars_per_year = 6 * 365  # 4h
        sharpe = (ret.mean() / ret.std()) * np.sqrt(bars_per_year)
    else:
        sharpe = 0.0
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    win_rate = len(wins) / max(1, len(trades))
    # max drawdown
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    max_dd = float(dd.min())
    return {
        "initial": initial,
        "final": float(final),
        "net_return": float(net),
        "sharpe": float(sharpe),
        "n_trades": len(trades),
        "win_rate": float(win_rate),
        "max_drawdown": max_dd,
        "avg_pnl_pct": float(np.mean([t["pnl_pct"] for t in trades])) if trades else 0.0,
    }


def _empty_result() -> dict:
    return {
        "trades": [],
        "equity": pd.Series(dtype=float, name="equity"),
        "stats": {"net_return": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0, "max_drawdown": 0.0},
    }
