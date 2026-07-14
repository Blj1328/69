"""回测引擎: 事件驱动, 逐K线推进, 输出完整绩效指标与资金曲线。

支持:
  - 多/空双向 (币圈)
  - 动能底线跟踪止损
  - 手续费/滑点
  - 同一时刻最多 max_positions 笔持仓 (本策略为单标的, 默认1笔)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .indicators import KineticConfig
from .signals import SignalEngine, SignalConfig
from .risk import RiskConfig, position_size, compute_stop, compute_take_profit, \
    update_trailing_stop, apply_cost


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    side: int               # 1 多 / -1 空
    qty: float
    pnl: float
    pnl_pct: float
    exit_reason: str        # signal / stop / tp / reverse
    entry_score: float


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: list
    metrics: dict
    positions_log: pd.DataFrame

    @property
    def n_trades(self) -> int:
        return len(self.trades)


def _metrics(eq: pd.Series, trades: list) -> dict:
    if eq.empty:
        return {}
    rets = eq.pct_change().fillna(0)
    total_ret = eq.iloc[-1] / eq.iloc[0] - 1
    n = len(eq)
    ann_factor = 365 * 24 if n > 0 else 1  # 小时级简化年化
    # 用Bar数量推算年化 (按1h周期近似)
    days = max(n / 24, 1e-9)
    ann = (1 + total_ret) ** (365 / days) - 1 if days > 0 else 0.0
    vol = rets.std() * np.sqrt(365 * 24) if rets.std() > 0 else 0.0
    sharpe = (rets.mean() / rets.std()) * np.sqrt(365 * 24) if rets.std() > 0 else 0.0
    # 最大回撤
    cummax = eq.cummax()
    dd = (eq - cummax) / cummax
    max_dd = dd.min()
    calmar = ann / abs(max_dd) if max_dd < 0 else 0.0

    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    avg_win = np.mean([t.pnl for t in wins]) if wins else 0.0
    avg_loss = np.mean([t.pnl for t in losses]) if losses else 0.0
    profit_factor = (sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))
                     if losses and sum(t.pnl for t in losses) != 0 else np.inf)
    expectancy = np.mean([t.pnl for t in trades]) if trades else 0.0
    return dict(
        total_return=total_ret, annual_return=ann, annual_vol=vol,
        sharpe=sharpe, max_drawdown=max_dd, calmar=calmar,
        n_trades=len(trades), win_rate=win_rate,
        avg_win=avg_win, avg_loss=avg_loss, profit_factor=profit_factor,
        expectancy=expectancy, final_equity=eq.iloc[-1],
    )


class Backtester:
    def __init__(self, kcfg: KineticConfig, scfg: SignalConfig, rcfg: RiskConfig):
        self.kcfg = kcfg
        self.scfg = scfg
        self.rcfg = rcfg
        self.engine = SignalEngine(kcfg, scfg)

    def run(self, main_df: pd.DataFrame, multi_tf: Optional[dict] = None,
            initial_capital: float = 10000.0,
            progress: bool = False) -> BacktestResult:
        scores = self.engine.generate(main_df, multi_tf)
        # 对齐: scores 与 main_df 同索引
        df = scores.copy()

        equity = initial_capital
        cash = initial_capital
        position = None  # dict(side, qty, entry_price, stop, tp, entry_time, entry_score)
        trades: list = []
        eq_curve = []
        pos_log = []

        cols = df.columns
        for i in range(len(df)):
            row = df.iloc[i]
            ts = df.index[i]
            high = row.get("high")
            low = row.get("low")
            close = row.get("close")
            sig = int(row.get("signal", 0))

            # ---- 持仓中: 先检查止损/止盈 (用当根 high/low) ----
            if position is not None:
                stopped = False
                exit_reason = None
                exit_price = None
                if position["side"] == 1:
                    if pd.notna(low) and low <= position["stop"]:
                        exit_price = position["stop"]
                        exit_reason = "stop"
                        stopped = True
                    elif pd.notna(high) and high >= position["tp"]:
                        exit_price = position["tp"]
                        exit_reason = "tp"
                        stopped = True
                else:
                    if pd.notna(high) and high >= position["stop"]:
                        exit_price = position["stop"]
                        exit_reason = "stop"
                        stopped = True
                    elif pd.notna(low) and low <= position["tp"]:
                        exit_price = position["tp"]
                        exit_reason = "tp"
                        stopped = True

                # 跟踪止损更新 (用收盘后的动能底线)
                if not stopped:
                    position["stop"] = update_trailing_stop(
                        position["stop"], position["side"], row, self.rcfg)

                # 反向信号 => 平仓
                if not stopped and sig != 0 and sig != position["side"]:
                    exit_price = close
                    exit_reason = "reverse"
                    stopped = True

                if stopped and exit_price is not None:
                    fill = apply_cost(exit_price, -position["side"], self.rcfg,
                                      is_entry=False)
                    gross = (fill - position["entry_price"]) * position["side"] * position["qty"]
                    cash += gross
                    pnl = gross
                    pnl_pct = (fill / position["entry_price"] - 1) * position["side"]
                    trades.append(Trade(
                        entry_time=position["entry_time"],
                        entry_price=position["entry_price"],
                        exit_time=ts, exit_price=fill,
                        side=position["side"], qty=position["qty"],
                        pnl=pnl, pnl_pct=pnl_pct,
                        exit_reason=exit_reason,
                        entry_score=position["entry_score"]))
                    pos_log.append(dict(time=ts, action="exit", side=position["side"],
                                        price=fill, reason=exit_reason, equity=cash))
                    position = None

            # ---- 无持仓: 检查开仓信号 ----
            if position is None and sig != 0:
                if sig == -1 and not self.rcfg.allow_short:
                    pass
                else:
                    entry_raw = close
                    entry = apply_cost(entry_raw, sig, self.rcfg, is_entry=True)
                    stop = compute_stop(entry_raw, sig, row, self.rcfg)
                    if sig == 1 and stop >= entry:
                        stop = entry * (1 - self.rcfg.fixed_pct)
                    if sig == -1 and stop <= entry:
                        stop = entry * (1 + self.rcfg.fixed_pct)
                    tp = compute_take_profit(entry, stop, sig, self.rcfg)
                    qty = position_size(cash, entry, stop, self.rcfg)
                    if qty > 0:
                        score = (row.get("long_score") if sig == 1
                                 else row.get("short_score"))
                        position = dict(side=sig, qty=qty, entry_price=entry,
                                        stop=stop, tp=tp, entry_time=ts,
                                        entry_score=float(score) if pd.notna(score) else 0.0)
                        pos_log.append(dict(time=ts, action="entry", side=sig,
                                            price=entry, reason="signal", equity=cash))

            # ---- 记录权益 ----
            if position is not None:
                mtm = (close - position["entry_price"]) * position["side"] * position["qty"]
                equity = cash + mtm
            else:
                equity = cash
            eq_curve.append(equity)

        eq_s = pd.Series(eq_curve, index=df.index, name="equity")
        m = _metrics(eq_s, trades)
        pos_df = pd.DataFrame(pos_log)
        return BacktestResult(equity_curve=eq_s, trades=trades,
                              metrics=m, positions_log=pos_df)
