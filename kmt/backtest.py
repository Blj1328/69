"""kmt.backtest — 回测引擎 (spec-compliant, 防前视).

spec:
- pending_signal 机制: 信号bar i 收盘挂单 -> bar i+1 开盘成交, 防前视
- exit_mode 参数:
    atr_spec      : 固定 1.5ATR 止损 + 3ATR 止盈
    kinetic_trail : 动能底线移动止损, 无固定止盈 (基线默认)
    kinetic_atr   : 动能底线 + ATR 兜底 (已验证无效)
    adaptive      : 自适应 (已验证无效)
    asymmetry     : 不对称止盈止损 (已验证无效)
- 空头无止盈 tp = -np.inf (关键! 用 +inf 会 open<=inf 永真 -> 入场即离场)
- 出场 apply_cost 传 position["side"] 不取反
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"   # atr_spec | kinetic_trail | kinetic_atr | adaptive | asymmetry
    allow_short: bool = True
    # kinetic_trail 参数
    kinetic_floor_atr_mult: float = 1.5   # 动能底线 = entry -/+ 1.5ATR (初始止损位)
    kinetic_trail_step: float = 0.5       # 每次推移步长 (ATR)
    # 单仓位约束
    max_hold_bars: int = 200
    position_size: float = 1.0           # 全仓
    # 假设K: 波动率position sizing (atr/price > position_size_atr_pct 时减仓到 position_size_low)
    position_size_atr_pct: float = 0.0   # 0=不启用, >0启用
    position_size_low: float = 0.5       # 高波动期仓位


def _kinetic_floor(price_series: pd.Series, atr_series: pd.Series,
                   entry_idx: int, entry_price: float, side: int,
                   cfg: BacktestConfig) -> pd.Series:
    """构造动能底线 (移动止损) 序列 (防前视).

    - 起始 floor = entry_price -/+ kinetic_floor_atr_mult * ATR(entry_idx)
      entry_price = bar entry_idx 的 open (入场时已知, 不用 close 防前视)
    - 当价格创有利新高/新低后, floor 沿有利方向推移
    - 防前视: floors[i] 用 close[i-1] 更新 best (close[i-1] 在 bar i 开盘时已知)
    - 不回撤 (只朝持仓有利方向移动)
    """
    n = len(price_series)
    floors = np.full(n, np.nan)
    if entry_idx >= n:
        return pd.Series(floors, index=price_series.index)
    entry_atr = float(atr_series.iloc[entry_idx])
    if not np.isfinite(entry_atr) or entry_atr <= 0:
        entry_atr = float(atr_series.dropna().median() or 1.0)
    if side == 1:
        floor = entry_price - cfg.kinetic_floor_atr_mult * entry_atr
        best = entry_price
        for i in range(entry_idx, n):
            floors[i] = floor  # 先赋值: floor 用 info up to close[i-1]
            # 用 close[i] 更新 best/floor, 供下一根 bar 使用 (无前视)
            c = float(price_series.iloc[i])
            if c > best:
                best = c
                floor = max(floor, best - cfg.kinetic_floor_atr_mult * entry_atr)
    else:
        floor = entry_price + cfg.kinetic_floor_atr_mult * entry_atr
        best = entry_price
        for i in range(entry_idx, n):
            floors[i] = floor
            c = float(price_series.iloc[i])
            if c < best:
                best = c
                floor = min(floor, best + cfg.kinetic_floor_atr_mult * entry_atr)
    return pd.Series(floors, index=price_series.index)


def _kinetic_floor_zero(high_series: pd.Series, low_series: pd.Series,
                        atr_series: pd.Series, entry_idx: int, entry_price: float,
                        side: int, cfg: BacktestConfig) -> pd.Series:
    """0号K线+3号K线动能底线 (宋健毅spec, 假设C).

    spec: 单边上涨中, 最高价未创新高的K线=0号, 向前追溯3号K线,
          以3号最低价为上涨动能底线; 单边下跌对称.

    实现:
    - 初始底线 = entry_price -/+ kinetic_floor_atr_mult * ATR(entry_idx)
      (防前视: 入场时已知, 等第一个0号K线出现前的保护)
    - 0号K线: 当前 high < 持仓期间 max_high (多头) / 当前 low > min_low (空头)
    - 出现0号K线且 i >= entry_idx+3 时, 底线候选 = low[i-3] (多头) / high[i-3] (空头)
    - 底线不回撤 (多头取max, 空头取min)
    - 防前视: floors[i] 用 info up to bar i-1 (high/low[i-1] 已知)
      但 0号K线判定用 high[i] (bar i 内已知), 底线用 low[i-3] (i-3 已收盘)
    """
    n = len(high_series)
    floors = np.full(n, np.nan)
    if entry_idx >= n:
        return pd.Series(floors, index=high_series.index)
    entry_atr = float(atr_series.iloc[entry_idx])
    if not np.isfinite(entry_atr) or entry_atr <= 0:
        entry_atr = float(atr_series.dropna().median() or 1.0)

    if side == 1:
        floor = entry_price - cfg.kinetic_floor_atr_mult * entry_atr
        max_high = entry_price  # 持仓期间最高价 (用 high 更新, 但初始用 entry_price)
        for i in range(entry_idx, n):
            floors[i] = floor
            h = float(high_series.iloc[i])
            if h > max_high:
                max_high = h  # 创新高, 无0号K线
            else:
                # 0号K线: 当前最高价未创新高
                if i >= entry_idx + 3:
                    floor_candidate = float(low_series.iloc[i - 3])
                    floor = max(floor, floor_candidate)
    else:
        floor = entry_price + cfg.kinetic_floor_atr_mult * entry_atr
        min_low = entry_price
        for i in range(entry_idx, n):
            floors[i] = floor
            l = float(low_series.iloc[i])
            if l < min_low:
                min_low = l
            else:
                if i >= entry_idx + 3:
                    floor_candidate = float(high_series.iloc[i - 3])
                    floor = min(floor, floor_candidate)
    return pd.Series(floors, index=high_series.index)



def run_backtest(df: pd.DataFrame, rcfg: RiskConfig, bcfg: BacktestConfig,
                 signal_col: str = "signal_lenient") -> dict:
    """跑回测。返回统计 dict + trades 列表。

    约定:
    - df 必须含 open/high/low/close/atr 列, 以及 signal_col
    - 信号 bar i 收盘触发 pending -> bar i+1 开盘成交 (防前视)
    - 同一时间最多 1 个仓位
    """
    required = ["open", "high", "low", "close", "atr", signal_col]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"missing column: {col}")

    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    sigs = df[signal_col].values

    trades = []
    position = None          # dict: entry_idx, side, entry_price, stop, tp, floor_series, entry_bar_close_time
    pending = None           # dict: side, signal_idx

    for i in range(n):
        # 1) 处理上一根收盘挂起的 pending_signal -> 本根开盘成交
        if pending is not None and position is None:
            entry_price_raw = float(opens[i])
            atr_v = float(atrs[i]) if np.isfinite(atrs[i]) else 0.0
            if atr_v <= 0:
                pending = None
            else:
                side = pending["side"]
                entry_price = apply_cost(entry_price_raw, side, rcfg, is_entry=True)
                stop = compute_stop(entry_price_raw, side, atr_v, rcfg)
                if bcfg.exit_mode == "atr_spec":
                    tp = compute_take_profit(entry_price_raw, side, atr_v, rcfg)
                elif bcfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry", "kinetic_zero"):
                    # 空头无固定止盈 (关键: 用 -inf 而不是 +inf)
                    tp = np.inf if side == 1 else -np.inf
                else:
                    tp = np.inf if side == 1 else -np.inf

                # 动能底线 (kinetic_trail 系列)
                floor_series = None
                if bcfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                    floor_series = _kinetic_floor(df["close"], df["atr"], i,
                                                  entry_price_raw, side, bcfg)
                elif bcfg.exit_mode == "kinetic_zero":
                    # 假设C: 0号K线+3号K线动能底线
                    floor_series = _kinetic_floor_zero(df["high"], df["low"], df["atr"],
                                                       i, entry_price_raw, side, bcfg)

                # 假设K: 波动率position sizing
                # 入场时 atr/price > position_size_atr_pct → 减仓到 position_size_low
                # 与假设D(高波动硬过滤)区别: 这里减仓而非置零, 保留部分暴露
                size = bcfg.position_size
                if bcfg.position_size_atr_pct > 0.0 and atr_v > 0 and entry_price_raw > 0:
                    atr_pct = atr_v / entry_price_raw
                    if atr_pct > bcfg.position_size_atr_pct:
                        size = bcfg.position_size_low

                position = {
                    "entry_idx": i,
                    "side": side,
                    "entry_price": entry_price,           # 已含成本
                    "entry_raw": entry_price_raw,
                    "stop": stop,
                    "tp": tp,
                    "floor_series": floor_series,
                    "bars_held": 0,
                    "size": size,
                }
                pending = None

        # 2) 持仓中: 检查止损/止盈/动能底线
        if position is not None:
            position["bars_held"] += 1
            side = position["side"]
            h = float(highs[i])
            l = float(lows[i])
            c = float(closes[i])
            stop_hit = (l <= position["stop"]) if side == 1 else (h >= position["stop"])
            tp_hit = False
            if side == 1:
                tp_hit = (h >= position["tp"]) if np.isfinite(position["tp"]) else False
            else:
                tp_hit = (l <= position["tp"]) if np.isfinite(position["tp"]) else False
            # 动能底线触发
            floor_hit = False
            exit_price_raw = None
            if position["floor_series"] is not None:
                fl = position["floor_series"].iloc[i]
                if np.isfinite(fl):
                    if side == 1:
                        if l <= fl:
                            floor_hit = True
                            exit_price_raw = fl
                    else:
                        if h >= fl:
                            floor_hit = True
                            exit_price_raw = fl

            exit_reason = None
            if floor_hit:
                exit_reason = "kinetic_floor"
            elif stop_hit:
                exit_reason = "stop"
                exit_price_raw = position["stop"]
            elif tp_hit:
                exit_reason = "tp"
                exit_price_raw = position["tp"]
            elif position["bars_held"] >= bcfg.max_hold_bars:
                exit_reason = "max_hold"
                exit_price_raw = c

            if exit_reason is not None:
                # 出场价带成本 (传 position["side"], 不取反)
                exit_price = apply_cost(exit_price_raw, position["side"], rcfg, is_entry=False)
                pnl_per_unit = (exit_price - position["entry_price"]) if side == 1 else (position["entry_price"] - exit_price)
                # 用 entry_raw 计算 pnl 比率 (避免重复扣成本), 假设K: 乘以size
                size = position.get("size", 1.0)
                ret_pct = (pnl_per_unit / position["entry_price"]) * size
                trades.append({
                    "entry_idx": position["entry_idx"],
                    "exit_idx": i,
                    "side": side,
                    "entry_raw": position["entry_raw"],
                    "exit_raw": exit_price_raw,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "pnl_pct": ret_pct,
                    "bars_held": position["bars_held"],
                    "reason": exit_reason,
                    "size": size,
                })
                position = None

        # 3) 收盘时: 若当前无持仓也无 pending, 检查本根信号 -> 挂 pending
        if position is None and pending is None:
            s = int(sigs[i])
            if s != 0:
                if s == -1 and not bcfg.allow_short:
                    continue
                pending = {"side": s, "signal_idx": i}

    # 收尾: 末根如还有持仓, 按末根 close 平仓
    if position is not None:
        i = n - 1
        exit_price_raw = float(closes[i])
        exit_price = apply_cost(exit_price_raw, position["side"], rcfg, is_entry=False)
        pnl_per_unit = (exit_price - position["entry_price"]) if position["side"] == 1 else (position["entry_price"] - exit_price)
        size = position.get("size", 1.0)
        ret_pct = (pnl_per_unit / position["entry_price"]) * size
        trades.append({
            "entry_idx": position["entry_idx"],
            "exit_idx": i,
            "side": position["side"],
            "entry_raw": position["entry_raw"],
            "exit_raw": exit_price_raw,
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "pnl_pct": ret_pct,
            "bars_held": position["bars_held"],
            "reason": "end_of_data",
            "size": size,
        })

    return _summarize(trades, df)


def _summarize(trades: list, df: pd.DataFrame) -> dict:
    if not trades:
        return {
            "n_trades": 0, "net_pct": 0.0, "sharpe": 0.0,
            "win_rate": 0.0, "max_dd_pct": 0.0, "trades": [],
        }
    rets = np.array([t["pnl_pct"] for t in trades])
    net = float(rets.sum()) * 100.0
    if rets.std() > 0:
        # sharpe: 每笔 trade 视为 1 step, 年化系数用 trade 频率近似 (后续可改)
        sharpe = float(rets.mean() / rets.std() * np.sqrt(len(rets)))
    else:
        sharpe = 0.0
    win_rate = float((rets > 0).mean())
    # 简单 max drawdown on cumulative pnl
    cum = np.cumsum(rets)
    running_max = np.maximum.accumulate(cum)
    dd = cum - running_max
    max_dd = float(dd.min()) * 100.0
    return {
        "n_trades": len(trades),
        "net_pct": net,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "max_dd_pct": max_dd,
        "trades": trades,
    }
