"""kmt.backtest - 回测引擎。

机制:
  - pending_signal: 信号 bar i 收盘挂单 → bar i+1 开盘成交 (防前视)
  - exit_mode:
      atr_spec      固定 1.5×ATR 止损 + 3×ATR 止盈
      kinetic_trail 动能底线移动止损, 无固定止盈
      kinetic_atr   (兼容, 同 kinetic_trail 但加 ATR 下限)
      adaptive      (兼容, 趋势市用kinetic_trail, 震荡市用atr_spec)
      asymmetry     (兼容, 多空不对称止盈)
  - 空头无止盈: tp = -np.inf (用 +inf 会导致 open<=inf 永真, 立即离场)
  - 出场 apply_cost 传 position["side"] 不取反
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"     # atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry
    risk: RiskConfig = field(default_factory=RiskConfig)
    position_size_pct: float = 1.0       # 每次开仓资金比例 (单仓位)
    allow_long: bool = True
    allow_short: bool = True
    regime_adx_threshold: float = 25.0   # adaptive: ADX>该值用kinetic_trail


def _mode_to_tp_for_short(exit_mode: str) -> float:
    """空头是否使用固定止盈。kinetic_trail 系列无固定止盈 → -inf"""
    if exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
        return -np.inf
    return np.nan  # atr_spec 会在外部计算


def run_backtest(df: pd.DataFrame, bt_cfg: BacktestConfig) -> Dict:
    """单标的回测。

    df: 已计算 signal / atr / kinetic_baseline / adx 等列
    返回 dict:
       trades: List[dict], equity_curve: pd.Series, net_return_pct, sharpe, n_trades, win_rate
    """
    if "signal" not in df.columns:
        raise ValueError("df must contain 'signal' column (run generate_signals first)")

    # 准备列
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    atr_v = df["atr"].values if "atr" in df.columns else np.full(len(df), np.nan)
    baseline = df["kinetic_baseline"].values if "kinetic_baseline" in df.columns else np.full(len(df), np.nan)
    baseline_spec_long = (df["kinetic_baseline_spec_long"].values
                          if "kinetic_baseline_spec_long" in df.columns
                          else np.full(len(df), np.nan))
    baseline_spec_short = (df["kinetic_baseline_spec_short"].values
                           if "kinetic_baseline_spec_short" in df.columns
                           else np.full(len(df), np.nan))
    adx_v = df["adx"].values if "adx" in df.columns else np.full(len(df), 0.0)
    signal = df["signal"].values
    index = df.index

    n = len(df)
    cash = 1.0  # 归一化资金
    position: Optional[Dict] = None
    trades: List[Dict] = []
    pending_signal = 0  # bar i 信号 → bar i+1 开盘入场

    equity = np.empty(n)
    cfg_risk = bt_cfg.risk

    for i in range(n):
        # ---- 1. 处理上一bar的pending信号 (bar i 开盘成交) ----
        if pending_signal != 0 and position is None:
            side = pending_signal
            entry_raw = open_[i]
            if not np.isnan(entry_raw) and not np.isnan(atr_v[i]):
                entry_price = apply_cost(entry_raw, side, cfg_risk, is_entry=True)
                stop = compute_stop(entry_raw, side, atr_v[i], cfg_risk)
                # 止盈: atr_spec 用固定3ATR; 其他模式空头无固定止盈, 多头也视模式而定
                if bt_cfg.exit_mode == "atr_spec":
                    tp_raw = compute_take_profit(entry_raw, side, atr_v[i], cfg_risk)
                else:
                    # kinetic_trail 系: 多头无固定止盈(用 np.inf 表示"未触及"); 空头无固定止盈(用 -np.inf)
                    tp_raw = np.inf if side == 1 else -np.inf
                position = {
                    "side": side,
                    "entry_price": entry_price,   # 已含成本, 用于净收益计算
                    "entry_raw": entry_raw,
                    "stop": stop,
                    "tp": tp_raw,
                    "entry_bar": i,
                    "peak_baseline_long": baseline[i] if side == 1 else np.nan,
                    "peak_baseline_short": baseline[i] if side == -1 else np.nan,
                }
            pending_signal = 0

        # ---- 2. 检查当前bar是否触发止损/止盈 (用 high/low) ----
        if position is not None:
            side = position["side"]
            hit_stop = False
            hit_tp = False
            exit_price_raw = np.nan

            # 更新动能底线 (kinetic_trail / kinetic_trail_spec 模式)
            if bt_cfg.exit_mode == "kinetic_trail_spec":
                # spec 版: 多头用 kinetic_baseline_spec_long, 空头用 kinetic_baseline_spec_short
                if side == 1:
                    cur_bl = baseline_spec_long[i]
                    if not np.isnan(cur_bl):
                        if np.isnan(position["peak_baseline_long"]) or cur_bl > position["peak_baseline_long"]:
                            position["peak_baseline_long"] = cur_bl
                        trail_stop = position["peak_baseline_long"]
                        # 多头移动止损只能上移 (最近0号K线的3号最低)
                        position["stop"] = max(position["stop"], trail_stop)
                else:
                    cur_bl = baseline_spec_short[i]
                    if not np.isnan(cur_bl):
                        if np.isnan(position["peak_baseline_short"]) or cur_bl < position["peak_baseline_short"]:
                            position["peak_baseline_short"] = cur_bl
                        trail_stop = position["peak_baseline_short"]
                        # 空头移动止损只能下移
                        position["stop"] = min(position["stop"], trail_stop)
            elif bt_cfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                # 原版: 用 EMA(EMA52,5) 惰性底线
                if not np.isnan(baseline[i]):
                    if side == 1:
                        if np.isnan(position["peak_baseline_long"]) or baseline[i] > position["peak_baseline_long"]:
                            position["peak_baseline_long"] = baseline[i]
                        # 移动止损 = max(初始 stop, 当前 baseline)
                        trail_stop = position["peak_baseline_long"]
                        if not np.isnan(trail_stop):
                            position["stop"] = max(position["stop"], trail_stop)
                    else:
                        if np.isnan(position["peak_baseline_short"]) or baseline[i] < position["peak_baseline_short"]:
                            position["peak_baseline_short"] = baseline[i]
                        trail_stop = position["peak_baseline_short"]
                        if not np.isnan(trail_stop):
                            position["stop"] = min(position["stop"], trail_stop)

            # 触发判定
            if side == 1:
                if low[i] <= position["stop"]:
                    hit_stop = True
                    exit_price_raw = min(position["stop"], open_[i]) if not np.isnan(open_[i]) else position["stop"]
                elif position["tp"] != np.inf and high[i] >= position["tp"]:
                    hit_tp = True
                    exit_price_raw = max(position["tp"], open_[i]) if not np.isnan(open_[i]) else position["tp"]
            else:
                if high[i] >= position["stop"]:
                    hit_stop = True
                    exit_price_raw = max(position["stop"], open_[i]) if not np.isnan(open_[i]) else position["stop"]
                elif position["tp"] != -np.inf and low[i] <= position["tp"]:
                    hit_tp = True
                    exit_price_raw = min(position["tp"], open_[i]) if not np.isnan(open_[i]) else position["tp"]

            if hit_stop or hit_tp:
                exit_price = apply_cost(exit_price_raw, position["side"], cfg_risk, is_entry=False)
                if side == 1:
                    ret = (exit_price - position["entry_price"]) / position["entry_price"]
                else:
                    ret = (position["entry_price"] - exit_price) / position["entry_price"]
                cash *= (1.0 + ret * bt_cfg.position_size_pct)
                trades.append({
                    "entry_bar": position["entry_bar"],
                    "exit_bar": i,
                    "side": side,
                    "entry_raw": position["entry_raw"],
                    "exit_raw": exit_price_raw,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "return": ret,
                    "reason": "stop" if hit_stop else "tp",
                    "entry_time": index[position["entry_bar"]],
                    "exit_time": index[i],
                })
                position = None

        # ---- 3. 收盘时若有信号, 挂pending (下一bar开盘入场) ----
        if position is None and pending_signal == 0:
            sig = int(signal[i])
            if sig == 1 and bt_cfg.allow_long:
                pending_signal = 1
            elif sig == -1 and bt_cfg.allow_short:
                pending_signal = -1

        # ---- 4. 记录权益 ----
        if position is not None:
            # 浮动权益按当前close估值
            side = position["side"]
            mark = apply_cost(close[i], position["side"], cfg_risk, is_entry=False)
            if side == 1:
                unreal = (mark - position["entry_price"]) / position["entry_price"]
            else:
                unreal = (position["entry_price"] - mark) / position["entry_price"]
            equity[i] = cash * (1.0 + unreal * bt_cfg.position_size_pct)
        else:
            equity[i] = cash

    equity_series = pd.Series(equity, index=index, name="equity")
    net_ret = float(equity_series.iloc[-1] / equity_series.iloc[0] - 1.0)
    # sharpe: 按bar收益
    bar_ret = equity_series.pct_change().fillna(0.0)
    if bar_ret.std() > 0:
        # 假设4h bar, 1年 = 2190 bars, 年化 sqrt(2190)
        sharpe = float(bar_ret.mean() / bar_ret.std() * np.sqrt(2190))
    else:
        sharpe = 0.0
    n_trades = len(trades)
    if n_trades > 0:
        wins = sum(1 for t in trades if t["return"] > 0)
        win_rate = wins / n_trades
    else:
        win_rate = 0.0

    return {
        "trades": trades,
        "equity_curve": equity_series,
        "net_return_pct": net_ret * 100.0,
        "sharpe": sharpe,
        "n_trades": n_trades,
        "win_rate": win_rate,
    }
