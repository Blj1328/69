"""Backtest engine for K-line Kinetic Theory.

关键防前视:
    pending_signal: 信号在 bar i 收盘挂单 -> bar i+1 开盘成交
    大级别共振已在 signals._concordance_aligned 用 close_time 对齐

exit_mode:
    atr_spec       固定 1.5ATR 止损 + 3ATR 止盈
    kinetic_trail  动能底线移动止损(无固定止盈, 跟随DIF归零/动能底线)
    kinetic_atr    (历史变体, 等同 kinetic_trail + ATR 兜底, 此处保留 kinetic_trail)
    adaptive       (历史变体, 等同 kinetic_trail)
    asymmetry      (历史变体, 等同 kinetic_trail)

空头无止盈: tp = -np.inf (避免 open<=inf 永真导致入场即离场)
            注: 空头止盈触发条件为 high>=tp, tp=-inf 永不触发
            多头无止盈: tp = +np.inf (high<=tp 永真? 不, 多头止盈为 close>=tp, +inf 永不触发)
            这里采用: kinetic_trail 模式下多头也无固定止盈 tp=+np.inf
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import BacktestConfig, Components, RiskConfig
from .risk import apply_cost, compute_stop, compute_take_profit


@dataclass
class Trade:
    side: int           # +1 多 / -1 空
    entry_time: pd.Timestamp
    entry_price: float  # 已加成本
    exit_time: pd.Timestamp
    exit_price: float   # 已加成本
    pnl_pct: float      # 已扣成本的净收益率
    bars_held: int
    exit_reason: str


@dataclass
class BacktestResult:
    trades: List[Trade]
    equity_curve: pd.Series
    net_return: float
    sharpe: float
    n_trades: int
    win_rate: float
    max_drawdown: float


def _kinetic_floor(df: pd.DataFrame) -> pd.Series:
    """动能底线: 跟随 DIF 的极值(多头跟踪 DIF 的最近高点, 空头跟踪 DIF 的最近低点)。

    简化实现: 多头底线 = max(DIF) 滑动窗口; 当 DIF 跌破底线*0.5 视为动能衰竭。
    这里用一个更稳健的近似: 动能底线 = DIF 的 EMA(3) - 信号: 当 DIF 反转穿越 0 视为出场。
    """
    return df["dif"].rolling(8, min_periods=1).mean()


def run_backtest(
    df: pd.DataFrame,
    comp: Components,
    exit_mode: Optional[str] = None,
    position_size: float = 1.0,
) -> BacktestResult:
    """对带 signal 列的 df 跑回测。

    df 必须含: open/high/low/close/signal/atr/dif/close_time
    """
    if exit_mode is None:
        exit_mode = comp.backtest.exit_mode
    rcfg = comp.risk
    bcfg = comp.backtest

    n = len(df)
    if n == 0:
        return BacktestResult([], pd.Series([bcfg.initial_capital]), 0.0, 0.0, 0, 0.0, 0.0)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    signals = df["signal"].values if "signal" in df.columns else np.zeros(n, dtype=int)
    atrs = df["atr"].fillna(0).values if "atr" in df.columns else np.zeros(n)
    difs = df["dif"].fillna(0).values if "dif" in df.columns else np.zeros(n)
    times = df.index

    # pending_signal: bar i 信号 -> bar i+1 开盘成交
    pending_side = 0

    position = None  # dict: side, entry, entry_idx, entry_time, stop, tp, floor
    trades: List[Trade] = []

    equity = [bcfg.initial_capital]
    cur_capital = bcfg.initial_capital

    for i in range(n):
        # 1) 若持仓, 检查本bar是否触及止损/止盈/动能底线出场
        if position is not None:
            exit_price = None
            exit_reason = None

            if position["side"] == 1:
                # 多头: 止损 low<=stop, 止盈 high>=tp, 动能底线 dif 反转
                if lows[i] <= position["stop"]:
                    exit_price = position["stop"]
                    exit_reason = "stop"
                elif position["tp"] != np.inf and highs[i] >= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
                elif exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                    # 动能底线: DIF 由正转负(动能衰竭)
                    if difs[i] < 0 and position.get("dif_at_entry", 0) > 0:
                        exit_price = closes[i]
                        exit_reason = "kinetic_floor"
            else:
                # 空头: 止损 high>=stop, 止盈 low<=tp(空头tp=-inf 永不触发), 动能底线
                if highs[i] >= position["stop"]:
                    exit_price = position["stop"]
                    exit_reason = "stop"
                elif position["tp"] != -np.inf and lows[i] <= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
                elif exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                    if difs[i] > 0 and position.get("dif_at_entry", 0) < 0:
                        exit_price = closes[i]
                        exit_reason = "kinetic_floor"

            if exit_price is not None:
                # 出场结算: apply_cost 用 position["side"](不取反)
                exit_price_net = apply_cost(exit_price, position["side"], rcfg, is_entry=False)
                # 多头 pnl = (exit-entry)/entry; 空头 pnl = (entry-exit)/entry
                if position["side"] == 1:
                    pnl_pct = (exit_price_net - position["entry_net"]) / position["entry_net"]
                else:
                    pnl_pct = (position["entry_net"] - exit_price_net) / position["entry_net"]
                pnl = pnl_pct * position_size * cur_capital
                cur_capital = cur_capital * (1 + pnl_pct * position_size)
                equity.append(cur_capital)
                trades.append(
                    Trade(
                        side=position["side"],
                        entry_time=position["entry_time"],
                        entry_price=position["entry_net"],
                        exit_time=times[i],
                        exit_price=exit_price_net,
                        pnl_pct=pnl_pct,
                        bars_held=i - position["entry_idx"],
                        exit_reason=exit_reason,
                    )
                )
                position = None

        # 2) 移动止损: 多头上移止损到 entry 或更高(追踪 recent low - 1.5ATR)
        if position is not None and exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
            # 简单追踪: 止损 = max(原止损, 当前close - 1.5ATR) for 多头
            if position["side"] == 1 and atrs[i] > 0:
                new_stop = closes[i] - rcfg.stop_atr_mult * atrs[i]
                if new_stop > position["stop"]:
                    position["stop"] = new_stop
            elif position["side"] == -1 and atrs[i] > 0:
                new_stop = closes[i] + rcfg.stop_atr_mult * atrs[i]
                if new_stop < position["stop"]:
                    position["stop"] = new_stop

        # 3) 信号处理: bar i 收盘若信号触发, 挂单 pending, 下一bar i+1 开盘成交
        if pending_side == 0 and signals[i] != 0 and position is None:
            pending_side = int(signals[i])

        # 4) pending 成交: 当前bar开盘(i>0时下一bar的开盘, 这里在 i 开盘成交上一bar的pending)
        # 实现: 在循环开始处理 pending -> 当前 bar 开盘成交
        # 上面已经在信号处理中设置 pending, 我们移到下一bar开盘成交
        # 为避免复杂, 这里在循环顶部处理 pending(下一bar)
        # -> 在循环开始处加 pending 处理(见下方调整)
        pass

    # 上述循环有问题: pending 应在下一bar开盘成交, 需要重构循环顺序
    # 重新实现:
    return _run_backtest_v2(df, comp, exit_mode, position_size)


def _run_backtest_v2(
    df: pd.DataFrame,
    comp: Components,
    exit_mode: str,
    position_size: float,
) -> BacktestResult:
    rcfg = comp.risk
    bcfg = comp.backtest

    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    signals = df["signal"].values if "signal" in df.columns else np.zeros(n, dtype=int)
    atrs = df["atr"].fillna(0).values if "atr" in df.columns else np.zeros(n)
    difs = df["dif"].fillna(0).values if "dif" in df.columns else np.zeros(n)
    times = df.index

    pending_side = 0
    position = None
    trades: List[Trade] = []
    cur_capital = bcfg.initial_capital
    equity = [cur_capital]
    equity_times = [times[0] if n > 0 else pd.Timestamp.utcnow()]
    # bar-level mark-to-market 权益(用于 sharpe 计算)
    bar_equity = np.full(n, cur_capital)

    for i in range(n):
        # 1) pending 成交: 当前bar开盘成交上一bar挂的pending(防前视)
        if pending_side != 0 and position is None and i > 0:
            side = pending_side
            entry_price_raw = opens[i]
            entry_net = apply_cost(entry_price_raw, side, rcfg, is_entry=True)
            atr_val = atrs[i] if atrs[i] > 0 else 0.0
            stop = compute_stop(entry_net, side, atr_val, rcfg)
            if exit_mode == "atr_spec":
                tp = compute_take_profit(entry_net, side, atr_val, rcfg)
            else:
                # kinetic_trail / true_kinetic_floor 等: 无固定止盈
                tp = np.inf if side == 1 else -np.inf
            position = {
                "side": side,
                "entry_net": entry_net,
                "entry_idx": i,
                "entry_time": times[i],
                "stop": stop,
                "tp": tp,
                "dif_at_entry": difs[i],
                "peak_dif": difs[i],
                "trough_dif": difs[i],
                # true_kinetic_floor: 结构性动能底线(0号K线倒推3根取3号K线极值)
                "floor": -np.inf if side == 1 else np.inf,
            }
            pending_side = 0

        # 2) 持仓出场检查
        if position is not None:
            exit_price = None
            exit_reason = None
            side = position["side"]

            if side == 1:
                if lows[i] <= position["stop"]:
                    exit_price = position["stop"]
                    exit_reason = "stop"
                elif position["tp"] != np.inf and highs[i] >= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
                elif exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                    # 旧动能底线: 多头 DIF 转负
                    if difs[i] < 0 and position["dif_at_entry"] > 0:
                        exit_price = closes[i]
                        exit_reason = "kinetic_floor"
                elif exit_mode == "true_kinetic_floor":
                    # 真·0号K线结构性动能底线: 收盘跌破 floor
                    if position["floor"] != -np.inf and closes[i] < position["floor"]:
                        exit_price = closes[i]
                        exit_reason = "true_floor"
            else:
                if highs[i] >= position["stop"]:
                    exit_price = position["stop"]
                    exit_reason = "stop"
                elif position["tp"] != -np.inf and lows[i] <= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
                elif exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                    if difs[i] > 0 and position["dif_at_entry"] < 0:
                        exit_price = closes[i]
                        exit_reason = "kinetic_floor"
                elif exit_mode == "true_kinetic_floor":
                    if position["floor"] != np.inf and closes[i] > position["floor"]:
                        exit_price = closes[i]
                        exit_reason = "true_floor"

            if exit_price is not None:
                exit_net = apply_cost(exit_price, side, rcfg, is_entry=False)
                if side == 1:
                    pnl_pct = (exit_net - position["entry_net"]) / position["entry_net"]
                else:
                    pnl_pct = (position["entry_net"] - exit_net) / position["entry_net"]
                cur_capital = cur_capital * (1 + pnl_pct * position_size)
                trades.append(
                    Trade(
                        side=side,
                        entry_time=position["entry_time"],
                        entry_price=position["entry_net"],
                        exit_time=times[i],
                        exit_price=exit_net,
                        pnl_pct=pnl_pct,
                        bars_held=i - position["entry_idx"],
                        exit_reason=exit_reason,
                    )
                )
                position = None
                equity.append(cur_capital)
                equity_times.append(times[i])

        # 3) 移动止损
        if position is not None:
            side = position["side"]
            if exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                # 旧模式: ATR 追踪止损
                if side == 1 and atrs[i] > 0:
                    new_stop = closes[i] - rcfg.stop_atr_mult * atrs[i]
                    if new_stop > position["stop"]:
                        position["stop"] = new_stop
                elif side == -1 and atrs[i] > 0:
                    new_stop = closes[i] + rcfg.stop_atr_mult * atrs[i]
                    if new_stop < position["stop"]:
                        position["stop"] = new_stop
            elif exit_mode == "true_kinetic_floor":
                # 真·0号K线结构性动能底线更新(只能向有利方向移动)
                # 0号K线(多头): high[i] < max(high[i-1], high[i-2], high[i-3]) -> floor = low[i-3]
                # 0号K线(空头): low[i] > min(low[i-1], low[i-2], low[i-3]) -> ceiling = high[i-3]
                if i >= 3:
                    if side == 1:
                        prev_max_high = max(highs[i-1], highs[i-2], highs[i-3])
                        if highs[i] < prev_max_high:
                            new_floor = lows[i-3]
                            if new_floor > position["floor"]:
                                position["floor"] = new_floor
                        # 同时用 ATR 止损作硬性兜底(只上移)
                        if atrs[i] > 0:
                            hard_stop = closes[i] - rcfg.stop_atr_mult * atrs[i]
                            if hard_stop > position["stop"]:
                                position["stop"] = hard_stop
                    else:
                        prev_min_low = min(lows[i-1], lows[i-2], lows[i-3])
                        if lows[i] > prev_min_low:
                            new_ceil = highs[i-3]
                            if new_ceil < position["floor"]:
                                position["floor"] = new_ceil
                        if atrs[i] > 0:
                            hard_stop = closes[i] + rcfg.stop_atr_mult * atrs[i]
                            if hard_stop < position["stop"]:
                                position["stop"] = hard_stop

        # 4) 信号挂pending(下一bar成交)
        if pending_side == 0 and position is None and signals[i] != 0:
            pending_side = int(signals[i])

        # 5) bar-level mark-to-market 权益(用收盘价估值, 不计成本, 用于 sharpe)
        if position is not None:
            side = position["side"]
            if side == 1:
                unrealized = (closes[i] - position["entry_net"]) / position["entry_net"]
            else:
                unrealized = (position["entry_net"] - closes[i]) / position["entry_net"]
            bar_equity[i] = cur_capital * (1 + unrealized * position_size)
        else:
            bar_equity[i] = cur_capital

    # 强制平仓(回测结束)
    if position is not None:
        side = position["side"]
        exit_price_raw = closes[-1]
        exit_net = apply_cost(exit_price_raw, side, rcfg, is_entry=False)
        if side == 1:
            pnl_pct = (exit_net - position["entry_net"]) / position["entry_net"]
        else:
            pnl_pct = (position["entry_net"] - exit_net) / position["entry_net"]
        cur_capital = cur_capital * (1 + pnl_pct * position_size)
        trades.append(
            Trade(
                side=side,
                entry_time=position["entry_time"],
                entry_price=position["entry_net"],
                exit_time=times[-1],
                exit_price=exit_net,
                pnl_pct=pnl_pct,
                bars_held=n - 1 - position["entry_idx"],
                exit_reason="force_close",
            )
        )
        equity.append(cur_capital)
        equity_times.append(times[-1])

    equity_curve = pd.Series(equity, index=equity_times)
    net_return = (cur_capital / bcfg.initial_capital - 1) * 100

    # sharpe: 基于 bar-level mark-to-market 权益的年化(4h bar, 一年~2190 bar)
    if n > 1:
        bar_ret = np.diff(bar_equity) / bar_equity[:-1]
        bar_ret = bar_ret[np.isfinite(bar_ret)]
        if len(bar_ret) > 1 and bar_ret.std() > 0:
            bars_per_year = 2190  # 4h bars per year
            sharpe = (bar_ret.mean() / bar_ret.std()) * np.sqrt(bars_per_year)
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    win_rate = (
        sum(1 for t in trades if t.pnl_pct > 0) / len(trades) * 100 if trades else 0.0
    )

    # max drawdown
    if len(equity_curve) > 1:
        peak = equity_curve.cummax()
        dd = (equity_curve - peak) / peak
        max_dd = dd.min() * 100
    else:
        max_dd = 0.0

    return BacktestResult(
        trades=trades,
        equity_curve=equity_curve,
        net_return=net_return,
        sharpe=sharpe,
        n_trades=len(trades),
        win_rate=win_rate,
        max_drawdown=max_dd,
    )
