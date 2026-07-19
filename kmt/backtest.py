"""kmt.backtest - 回测引擎 (spec-compliant, 防前视)。

核心机制:
  - pending_signal: 信号 bar i 收盘挂单 → bar i+1 开盘成交 (防前视)
  - exit_mode:
      atr_spec       : 固定 1.5 ATR 止损 + 3 ATR 止盈
      kinetic_trail  : 动能底线移动止损, 无固定止盈 (基线)
      kinetic_atr    : kinetic_trail + ATR 兜底 (已验证无效)
      adaptive       : 按 regime 切换止损 (已验证无效)
      asymmetry      : 多空不对称止损 (已验证无效)
  - 空头无止盈: tp = -np.inf (用 +inf 会 low<=inf 永真 → 入场即离场)
  - 出场 apply_cost 传 position["side"] 不取反
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


@dataclass
class BacktestConfig:
    """回测配置。"""
    exit_mode: str = "kinetic_trail"
    notional: float = 10000.0
    # kinetic_trail 参数
    trail_window: int = 20
    trail_atr_mult: float = 1.5
    # kinetic_3bar 参数 (宋健毅 0号K线/3号K线 理论忠实实现)
    # 0号K线 (多头): high[i] < high[i-1] 且 前3根 high 依次抬升
    # 3号K线 baseline = low[i-3] (多头) / high[i-3] (空头)
    # 仅在新 0号K线 出现时阶梯式更新 trail; 不加 ATR 缓冲
    kinetic_3bar_buffer_atr: float = 0.0   # 0 = 不加缓冲 (理论忠实); >0 = 加 buffer*ATR
    # adaptive 参数
    trend_stop_mult: float = 2.0
    range_stop_mult: float = 1.0
    # asymmetry 参数
    long_stop_mult: float = 1.5
    short_stop_mult: float = 1.0
    one_position_at_a_time: bool = True


def _kinetic_baseline(df: pd.DataFrame, i: int, side: int, entry_i: int,
                      cfg: BacktestConfig) -> Optional[float]:
    """动能底线 (多头为支撑下沿, 空头为阻力上沿)。"""
    w = cfg.trail_window
    start = max(entry_i, i - w + 1)
    if start > i:
        return None
    atr_v = df["atr"].iloc[i]
    if np.isnan(atr_v):
        return None
    if side == 1:
        baseline = df["low"].iloc[start:i + 1].min()
        return baseline - cfg.trail_atr_mult * atr_v
    else:
        baseline = df["high"].iloc[start:i + 1].max()
        return baseline + cfg.trail_atr_mult * atr_v


def _detect_zero_bar(df: pd.DataFrame, i: int, side: int, entry_i: int) -> bool:
    """检测当根 i 是否为宋健毅 0号K线 (多头: 高点不创新高且前3根依次抬升; 空头镜像)。

    要求 i >= entry_i + 3 (至少有3根历史K线可比较)。
    """
    if i < 3 or i - 3 < entry_i:
        return False
    highs = df["high"].values
    lows = df["low"].values
    if side == 1:
        # 多头 0号K线: high[i] < high[i-1] 且 high[i-1] > high[i-2] > high[i-3]
        return (highs[i] < highs[i - 1]) and (highs[i - 1] > highs[i - 2]) and (highs[i - 2] > highs[i - 3])
    else:
        # 空头 0号K线: low[i] > low[i-1] 且 low[i-1] < low[i-2] < low[i-3]
        return (lows[i] > lows[i - 1]) and (lows[i - 1] < lows[i - 2]) and (lows[i - 2] < lows[i - 3])


def _kinetic_3bar_baseline(df: pd.DataFrame, i: int, side: int,
                           cfg: BacktestConfig) -> Optional[float]:
    """计算 3号K线 baseline (i 为 0号K线, baseline = low[i-3] 或 high[i-3])。

    可选 ATR 缓冲: long 减 buffer*ATR, short 加 buffer*ATR。
    """
    if i < 3:
        return None
    atr_v = df["atr"].iloc[i]
    buf = cfg.kinetic_3bar_buffer_atr * (atr_v if not np.isnan(atr_v) else 0.0)
    if side == 1:
        return df["low"].iloc[i - 3] - buf
    else:
        return df["high"].iloc[i - 3] + buf


def _update_trail(position: Dict, df: pd.DataFrame, i: int, bcfg: BacktestConfig) -> None:
    """根据 exit_mode 更新 trail_stop_raw。"""
    side = position["side"]
    mode = bcfg.exit_mode
    atr_v = df["atr"].iloc[i]
    close_i = df["close"].iloc[i]
    if np.isnan(atr_v):
        return

    if mode in ("kinetic_trail", "kinetic_atr"):
        kb = _kinetic_baseline(df, i, side, position["entry_i"], bcfg)
        if kb is not None:
            if side == 1:
                position["trail_stop_raw"] = max(position["trail_stop_raw"], kb)
            else:
                if position["trail_stop_raw"] == -np.inf:
                    position["trail_stop_raw"] = kb
                else:
                    position["trail_stop_raw"] = min(position["trail_stop_raw"], kb)
        if mode == "kinetic_atr":
            # ATR 兜底 (兜底破坏惰性, 已验证无效, 保留对比)
            atr_stop = compute_stop(close_i, side, atr_v * 0.5, RiskConfig())
            if side == 1:
                position["trail_stop_raw"] = max(position["trail_stop_raw"], atr_stop)
            else:
                if position["trail_stop_raw"] == -np.inf:
                    position["trail_stop_raw"] = atr_stop
                else:
                    position["trail_stop_raw"] = min(position["trail_stop_raw"], atr_stop)
    elif mode == "adaptive":
        regime = position["regime_at_entry"]
        mult = bcfg.trend_stop_mult if regime != 0 else bcfg.range_stop_mult
        atr_stop = compute_stop(close_i, side, atr_v * mult / 1.5, RiskConfig())
        if side == 1:
            position["trail_stop_raw"] = max(position["trail_stop_raw"], atr_stop)
        else:
            if position["trail_stop_raw"] == -np.inf:
                position["trail_stop_raw"] = atr_stop
            else:
                position["trail_stop_raw"] = min(position["trail_stop_raw"], atr_stop)
    elif mode == "asymmetry":
        mult = bcfg.long_stop_mult if side == 1 else bcfg.short_stop_mult
        atr_stop = compute_stop(close_i, side, atr_v * mult / 1.5, RiskConfig())
        if side == 1:
            position["trail_stop_raw"] = max(position["trail_stop_raw"], atr_stop)
        else:
            if position["trail_stop_raw"] == -np.inf:
                position["trail_stop_raw"] = atr_stop
            else:
                position["trail_stop_raw"] = min(position["trail_stop_raw"], atr_stop)
    elif mode == "kinetic_3bar":
        # 宋健毅 0号K线/3号K线 忠实实现: 仅当 i 是 0号K线 时更新 baseline
        if _detect_zero_bar(df, i, side, position["entry_i"]):
            new_base = _kinetic_3bar_baseline(df, i, side, bcfg)
            if new_base is not None:
                if side == 1:
                    # 多头: trail 只上移
                    if position["trail_stop_raw"] == -np.inf or new_base > position["trail_stop_raw"]:
                        position["trail_stop_raw"] = new_base
                else:
                    # 空头: trail 只下移
                    if position["trail_stop_raw"] == np.inf or new_base < position["trail_stop_raw"]:
                        position["trail_stop_raw"] = new_base
    # atr_spec: 不更新 trail (固定 stop/tp)


def _check_exit(position: Dict, highs, lows, closes, i: int,
                bcfg: BacktestConfig) -> Optional[tuple]:
    """检查当根是否触发出场, 返回 (exit_raw, reason) 或 None。

    kinetic_3bar 模式: 用收盘价突破确认 (理论要求 "用收盘价判断, 别被盘中波动骗了"),
    需要 2 根连续收盘价跌破/突破 baseline 才出场。
    其他模式: 用当根 high/low 触及 stop/tp (标准 ATR 方式)。
    """
    side = position["side"]
    cur_stop = position["trail_stop_raw"]
    cur_tp = position["tp_raw"]
    use_close_break = bcfg.exit_mode == "kinetic_3bar"

    if use_close_break:
        # 收盘价突破确认: 连续 2 根 close 越线才出场
        # 出场价 = 第2根 close (确认时刻的收盘价, 比 stop 价更保守, 避免乐观偏差)
        if side == 1:
            if not np.isnan(cur_stop):
                if closes[i] < cur_stop:
                    position["break_count"] = position.get("break_count", 0) + 1
                    if position["break_count"] >= 2:
                        return closes[i], "stop"
                else:
                    position["break_count"] = 0
            if np.isfinite(cur_tp) and closes[i] >= cur_tp:
                return closes[i], "tp"
        else:
            if not np.isnan(cur_stop):
                if closes[i] > cur_stop:
                    position["break_count"] = position.get("break_count", 0) + 1
                    if position["break_count"] >= 2:
                        return closes[i], "stop"
                else:
                    position["break_count"] = 0
            if np.isfinite(cur_tp) and closes[i] <= cur_tp:
                return closes[i], "tp"
        return None

    # 标准 high/low 触及
    if side == 1:
        if not np.isnan(cur_stop) and lows[i] <= cur_stop:
            return cur_stop, "stop"
        if np.isfinite(cur_tp) and highs[i] >= cur_tp:
            return cur_tp, "tp"
    else:
        if not np.isnan(cur_stop) and highs[i] >= cur_stop:
            return cur_stop, "stop"
        if np.isfinite(cur_tp) and lows[i] <= cur_tp:
            return cur_tp, "tp"
    return None


def run_backtest(df: pd.DataFrame, rcfg: RiskConfig, bcfg: BacktestConfig,
                 signal_col: str = "signal_lenient") -> Dict:
    """对已含信号列的 df 执行回测。"""
    required = ["open", "high", "low", "close", "atr", signal_col]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"df 缺少列: {col}")

    sig = df[signal_col].fillna(0).astype(int).values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    index = df.index

    n = len(df)
    trades: List[Dict] = []
    position: Optional[Dict] = None
    pending: Optional[Dict] = None

    # 权益按 bar 记录: 起始 notional
    equity = np.full(n, bcfg.notional, dtype=float)
    realized = 0.0  # 累积已实现收益 (倍数, 1.0=初始)

    for i in range(n):
        # ---- 1) 处理 pending signal: bar i 开盘成交 ----
        if pending is not None and position is None and i < n:
            entry_raw = opens[i]
            if not np.isnan(entry_raw) and not np.isnan(atrs[i]) and entry_raw > 0:
                side = pending["side"]
                entry_price = apply_cost(entry_raw, side, rcfg, is_entry=True)
                atr_v = atrs[i]
                stop_raw = compute_stop(entry_raw, side, atr_v, rcfg)
                if bcfg.exit_mode == "atr_spec":
                    tp_raw = compute_take_profit(entry_raw, side, atr_v, rcfg)
                else:
                    tp_raw = np.inf if side == 1 else -np.inf  # 关键: 空头用 -inf
                position = {
                    "side": side,
                    "entry_i": i,
                    "entry_time": index[i],
                    "entry_price": entry_price,
                    "entry_raw": entry_raw,
                    "atr_at_entry": atr_v,
                    "stop_raw": stop_raw,
                    "tp_raw": tp_raw,
                    "trail_stop_raw": stop_raw,
                    "regime_at_entry": pending.get("regime", 0),
                    "quality_at_entry": pending.get("quality", 0.0),
                }
            pending = None

        # ---- 2) 持仓中: 更新 trail + 检查出场 ----
        if position is not None:
            _update_trail(position, df, i, bcfg)
            exit_info = _check_exit(position, highs, lows, closes, i, bcfg)
            if exit_info is not None:
                exit_raw, reason = exit_info
                exit_price = apply_cost(exit_raw, position["side"], rcfg, is_entry=False)
                if position["side"] == 1:
                    ret = (exit_price - position["entry_price"]) / position["entry_price"]
                else:
                    ret = (position["entry_price"] - exit_price) / position["entry_price"]
                trades.append({
                    "side": position["side"],
                    "entry_time": position["entry_time"],
                    "exit_time": index[i],
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "return": ret,
                    "reason": reason,
                    "hold_bars": i - position["entry_i"],
                })
                realized = realized + ret  # 简化: 累加收益率 (按固定 notional)
                position = None

        # ---- 3) 当根收盘: 若空仓, 检查信号 → 挂 pending (下根开盘成交) ----
        if position is None and pending is None and i + 1 < n:
            s = sig[i]
            if s != 0 and not np.isnan(atrs[i]) and not np.isnan(opens[i]):
                regime = int(df["signal_regime"].iloc[i]) if "signal_regime" in df.columns else 0
                quality = float(df["signal_quality"].iloc[i]) if "signal_quality" in df.columns else 0.0
                pending = {
                    "side": int(s),
                    "signal_i": i,
                    "regime": regime,
                    "quality": quality,
                }

        # ---- 4) 权益 (mark-to-market) ----
        if position is not None:
            side = position["side"]
            mtm = closes[i]
            if side == 1:
                unreal = (mtm - position["entry_price"]) / position["entry_price"]
            else:
                unreal = (position["entry_price"] - mtm) / position["entry_price"]
            equity[i] = bcfg.notional * (1.0 + realized + unreal)
        else:
            equity[i] = bcfg.notional * (1.0 + realized)

    # 平掉未平仓
    if position is not None:
        exit_raw = closes[-1]
        exit_price = apply_cost(exit_raw, position["side"], rcfg, is_entry=False)
        if position["side"] == 1:
            ret = (exit_price - position["entry_price"]) / position["entry_price"]
        else:
            ret = (position["entry_price"] - exit_price) / position["entry_price"]
        trades.append({
            "side": position["side"],
            "entry_time": position["entry_time"],
            "exit_time": index[-1],
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "return": ret,
            "reason": "eod",
            "hold_bars": len(df) - 1 - position["entry_i"],
        })
        realized += ret
        equity[-1] = bcfg.notional * (1.0 + realized)
        position = None

    equity_series = pd.Series(equity, index=index, name="equity")
    stats = _compute_stats(trades, equity_series)
    return {
        "trades": trades,
        "equity_curve": equity_series,
        "stats": stats,
    }


def _compute_stats(trades: List[Dict], equity: pd.Series) -> Dict:
    if not trades:
        return {
            "n_trades": 0, "win_rate": 0.0, "net_return": 0.0,
            "sharpe": 0.0, "max_dd": 0.0, "avg_hold": 0.0,
        }
    rets = [t["return"] for t in trades]
    wins = sum(1 for r in rets if r > 0)
    net = float(np.prod([1.0 + r for r in rets]) - 1.0)
    if len(rets) > 1:
        mu = float(np.mean(rets))
        sd = float(np.std(rets, ddof=1))
        # 年化 sharpe: 假设 4h bar, 1年=2190 bar, 平均持仓 hold_bars
        avg_hold = float(np.mean([t["hold_bars"] for t in trades]))
        bars_per_year = 2190.0  # 4h bars per year
        trades_per_year = bars_per_year / max(avg_hold, 1.0)
        sharpe = mu / sd * np.sqrt(trades_per_year) if sd > 0 else 0.0
    else:
        sharpe = 0.0
        avg_hold = float(np.mean([t["hold_bars"] for t in trades]))
    if len(equity) > 1:
        peak = equity.cummax()
        dd = (equity - peak) / peak
        max_dd = float(dd.min())
    else:
        max_dd = 0.0
    return {
        "n_trades": len(trades),
        "win_rate": wins / len(trades),
        "net_return": net,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "avg_hold": avg_hold,
    }


if __name__ == "__main__":
    np.random.seed(0)
    n = 1000
    idx = pd.date_range("2024-01-01", periods=n, freq="4h")
    px = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        "open": px, "high": px + 1, "low": px - 1, "close": px,
        "volume": np.random.rand(n) * 1000,
    }, index=idx)
    df.index.name = "close_time"

    from .indicators import KineticConfig
    from .signals import generate
    kcfg = KineticConfig()
    df = generate(df, kcfg)
    df["atr"] = df["atr"].ffill().fillna(0)

    from .risk import RiskConfig
    rcfg = RiskConfig()
    bcfg = BacktestConfig(exit_mode="kinetic_trail")
    res = run_backtest(df, rcfg, bcfg, signal_col="signal_lenient")
    print("stats:", res["stats"])
    print("trades:", len(res["trades"]))
