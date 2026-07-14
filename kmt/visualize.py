"""可视化: 绘制 K线 + 动能底线/警戒线 + 归零轴振荡器(DIF) + 信号标记。

输出 PNG 图片, 便于复盘与归零轴形态直观识别。
"""
from __future__ import annotations

from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all


def _plot_candles(ax, df: pd.DataFrame, n_bars: int = 200):
    d = df.iloc[-n_bars:]
    width = 0.6
    for t, row in d.iterrows():
        color = "#d65f5f" if row["close"] < row["open"] else "#5fba7d"
        ax.vlines(t, row["low"], row["high"], color=color, linewidth=0.8)
        lo = min(row["open"], row["close"])
        hi = max(row["open"], row["close"])
        ax.bar(t, hi - lo, bottom=lo, width=width, color=color,
               edgecolor=color, linewidth=0.5)
    ax.set_ylabel("价格")


def plot_strategy(df: pd.DataFrame, scores: Optional[pd.DataFrame] = None,
                  cfg: Optional[KineticConfig] = None,
                  n_bars: int = 200, save_path: str = "strategy.png",
                  title: str = "K线动能理论 · 归零轴形态策略"):
    """绘制策略图: 价格+动能线 + 归零轴振荡器 + 信号。"""
    cfg = cfg or KineticConfig()
    df = compute_all(df, cfg) if "dif" not in df.columns else df
    d = df.iloc[-n_bars:]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.2]})
    fig.suptitle(title, fontsize=14)

    _plot_candles(ax1, df, n_bars)

    # 动能底线 / 警戒线
    if "kinetic_bottom_line" in d.columns:
        ax1.plot(d.index, d["kinetic_bottom_line"], "--",
                 color="#1f77b4", linewidth=1.1, label="Up Kinetic Bottom (support)")
    if "kinetic_warning_line" in d.columns:
        ax1.plot(d.index, d["kinetic_warning_line"], "--",
                 color="#ff7f0e", linewidth=1.1, label="Dn Kinetic Warning (resist)")

    # 0号K线标记
    if "is_zero_k_up" in d.columns:
        zku = d[d["is_zero_k_up"]]
        ax1.scatter(zku.index, zku["high"] * 1.005, marker="v",
                    color="blue", s=30, label="0#K (up)")
    if "is_zero_k_down" in d.columns:
        zkd = d[d["is_zero_k_down"]]
        ax1.scatter(zkd.index, zkd["low"] * 0.995, marker="^",
                    color="orange", s=30, label="0#K (down)")
    ax1.legend(loc="best", fontsize=7)
    ax1.grid(True, alpha=0.3)

    # 归零轴振荡器 (DIF / DEA / HIST)
    ax2.axhline(0, color="black", linewidth=0.8)
    if "hist" in d.columns:
        colors = ["#d65f5f" if v < 0 else "#5fba7d" for v in d["hist"]]
        ax2.bar(d.index, d["hist"], color=colors, width=0.7, alpha=0.6)
    if "dif" in d.columns:
        ax2.plot(d.index, d["dif"], color="blue", linewidth=1.0, label="DIF (zero-axis osc)")
    if "dea" in d.columns:
        ax2.plot(d.index, d["dea"], color="orange", linewidth=1.0, label="DEA")
    ax2.set_ylabel("Kinetic Zero-Axis")
    ax2.legend(loc="best", fontsize=7)
    ax2.grid(True, alpha=0.3)

    # 信号标记
    if scores is not None and "signal" in scores.columns:
        s = scores.reindex(d.index)
        buy = s[s["signal"] == 1]
        sell = s[s["signal"] == -1]
        if not buy.empty:
            ax1.scatter(buy.index, d.loc[buy.index, "low"] * 0.99,
                        marker="^", color="red", s=80, zorder=5, label="LONG")
        if not sell.empty:
            ax1.scatter(sell.index, d.loc[sell.index, "high"] * 1.01,
                        marker="v", color="green", s=80, zorder=5, label="SHORT")

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def plot_equity(equity: pd.Series, trades: list, save_path: str = "equity.png"):
    """绘制资金曲线 + 交易点。"""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(equity.index, equity.values, color="#1f77b4", linewidth=1.2, label="权益")
    cummax = equity.cummax()
    ax.fill_between(equity.index, equity.values, cummax.values,
                    color="#d65f5f", alpha=0.15, label="回撤")
    for t in trades:
        color = "red" if t.pnl > 0 else "green"
        ax.axvline(t.exit_time, color=color, alpha=0.2, linewidth=0.5)
    ax.set_title("资金曲线")
    ax.set_ylabel("权益")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path
