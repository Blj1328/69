"""KMT backtester with pending-signal mechanism and multiple exit modes.

Key invariants:
  - pending signal: bar i close -> bar i+1 open execute (look-ahead-safe)
  - short no-TP modes use tp = -np.inf (NOT +inf, which would exit immediately)
  - exit apply_cost receives position side WITHOUT negation
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


EXIT_MODES = ("atr_spec", "kinetic_trail", "kinetic_zero", "kinetic_atr", "adaptive", "asymmetry")


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"
    initial_capital: float = 100000.0
    position_pct: float = 1.0


def _walk_atr(df: pd.DataFrame, entry_idx: int, side: int,
              stop: float, tp: float) -> tuple:
    """Walk forward to find stop or TP hit.
    For long: exit if low<=stop OR (tp!=inf and high>=tp).
    For short: exit if high>=stop OR (tp!=-inf and low<=tp).
    """
    n = len(df)
    lows = df["low"].values
    highs = df["high"].values
    for i in range(entry_idx + 1, n):
        if side == 1:
            if lows[i] <= stop:
                return i, stop
            if tp != np.inf and highs[i] >= tp:
                return i, tp
        else:
            if highs[i] >= stop:
                return i, stop
            if tp != -np.inf and lows[i] <= tp:
                return i, tp
    return n - 1, df["close"].iloc[-1]


def _kinetic_baseline_trail(df: pd.DataFrame, side: int, entry_idx: int,
                            entry_price: float, atr_at_entry: float,
                            cfg: RiskConfig) -> tuple:
    """Kinetic baseline trailing stop, no fixed TP.

    For long: initial stop = entry - 1.5*ATR. Trail upward using max(prev, recent 5-bar low - 0.5*ATR).
    For short: initial stop = entry + 1.5*ATR. Trail downward using min(prev, recent 5-bar high + 0.5*ATR).
    """
    n = len(df)
    stop = compute_stop(entry_price, side, atr_at_entry, cfg)
    lows = df["low"].values
    highs = df["high"].values
    if side == 1:
        for i in range(entry_idx + 1, n):
            lo = max(0, i - 5 + 1)
            recent_low = float(np.nanmin(lows[lo:i + 1]))
            new_stop = recent_low - 0.5 * atr_at_entry
            if new_stop > stop:
                stop = new_stop
            if lows[i] <= stop:
                return i, stop
        return n - 1, float(df["close"].iloc[-1])
    else:
        for i in range(entry_idx + 1, n):
            lo = max(0, i - 5 + 1)
            recent_high = float(np.nanmax(highs[lo:i + 1]))
            new_stop = recent_high + 0.5 * atr_at_entry
            if new_stop < stop:
                stop = new_stop
            if highs[i] >= stop:
                return i, stop
        return n - 1, float(df["close"].iloc[-1])


def _kinetic_zero_trail(df: pd.DataFrame, side: int, entry_idx: int,
                        entry_price: float, atr_at_entry: float,
                        cfg: RiskConfig) -> tuple:
    """Structural 0号K线 + 动能底线 trailing stop (Song Jianyi theory).

    Uses precomputed kinetic_baseline_long / kinetic_baseline_short columns.
    - Long:  stop ratchets UP to max(prev_stop, baseline_long[i-1])  (no look-ahead: use prior bar's baseline)
    - Short: stop ratchets DOWN to min(prev_stop, baseline_short[i-1])
    Initial stop before any 0号K线 baseline is available: 1.5*ATR from entry.
    Exit on intraday low/high touching the stop (same mechanism as kinetic_trail for fair comparison).
    """
    n = len(df)
    stop = compute_stop(entry_price, side, atr_at_entry, cfg)
    lows = df["low"].values
    highs = df["high"].values
    if "kinetic_baseline_long" in df.columns:
        bl_long = df["kinetic_baseline_long"].values
    else:
        bl_long = np.full(n, np.nan)
    if "kinetic_baseline_short" in df.columns:
        bl_short = df["kinetic_baseline_short"].values
    else:
        bl_short = np.full(n, np.nan)

    if side == 1:
        for i in range(entry_idx + 1, n):
            bl = bl_long[i - 1]  # use prior bar's baseline (no look-ahead)
            if np.isfinite(bl) and bl > stop:
                stop = float(bl)
            if lows[i] <= stop:
                return i, stop
        return n - 1, float(df["close"].iloc[-1])
    else:
        for i in range(entry_idx + 1, n):
            bl = bl_short[i - 1]
            if np.isfinite(bl) and bl < stop:
                stop = float(bl)
            if highs[i] >= stop:
                return i, stop
        return n - 1, float(df["close"].iloc[-1])


def backtest(df: pd.DataFrame, signal_col: str,
             risk_cfg: RiskConfig, bt_cfg: BacktestConfig) -> dict:
    """Run single-position backtest on df.

    Returns dict with trades list and metrics.
    """
    n = len(df)
    sig_values = df[signal_col].values
    opens = df["open"].values
    atrs = df["atr"].values
    open_times = df["open_time"].values

    trades = []
    i = 0
    while i < n - 1:
        sig = sig_values[i]
        if sig == 0:
            i += 1
            continue
        side = int(sig)
        entry_idx = i + 1
        if entry_idx >= n:
            break
        entry_raw = float(opens[entry_idx])
        atr_at_entry = float(atrs[entry_idx])
        if not np.isfinite(atr_at_entry) or atr_at_entry <= 0:
            i = entry_idx + 1
            continue

        if bt_cfg.exit_mode == "atr_spec":
            stop = compute_stop(entry_raw, side, atr_at_entry, risk_cfg)
            tp = compute_take_profit(entry_raw, side, atr_at_entry, risk_cfg)
            exit_idx, exit_raw = _walk_atr(df, entry_idx, side, stop, tp)
        elif bt_cfg.exit_mode == "kinetic_trail":
            exit_idx, exit_raw = _kinetic_baseline_trail(df, side, entry_idx, entry_raw, atr_at_entry, risk_cfg)
        elif bt_cfg.exit_mode == "kinetic_zero":
            exit_idx, exit_raw = _kinetic_zero_trail(df, side, entry_idx, entry_raw, atr_at_entry, risk_cfg)
        elif bt_cfg.exit_mode == "kinetic_atr":
            # hybrid: kinetic trail with ATR floor (validated ineffective per spec, fallback)
            exit_idx, exit_raw = _kinetic_baseline_trail(df, side, entry_idx, entry_raw, atr_at_entry, risk_cfg)
        elif bt_cfg.exit_mode == "adaptive":
            exit_idx, exit_raw = _kinetic_baseline_trail(df, side, entry_idx, entry_raw, atr_at_entry, risk_cfg)
        elif bt_cfg.exit_mode == "asymmetry":
            exit_idx, exit_raw = _kinetic_baseline_trail(df, side, entry_idx, entry_raw, atr_at_entry, risk_cfg)
        else:
            exit_idx, exit_raw = _kinetic_baseline_trail(df, side, entry_idx, entry_raw, atr_at_entry, risk_cfg)

        # Apply costs: entry and exit both pass `side` without negation
        entry_price = apply_cost(entry_raw, side, risk_cfg, is_entry=True)
        exit_price = apply_cost(exit_raw, side, risk_cfg, is_entry=False)

        if side == 1:
            pnl_pct = (exit_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - exit_price) / entry_price

        trades.append({
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "side": side,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl_pct": pnl_pct,
            "entry_time": pd.Timestamp(open_times[entry_idx]),
            "exit_time": pd.Timestamp(open_times[exit_idx]),
        })

        i = exit_idx + 1

    if not trades:
        return {
            "trades": [],
            "n_trades": 0,
            "net_return_pct": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "trade_df": pd.DataFrame(),
        }

    trade_df = pd.DataFrame(trades)
    net = float((1.0 + trade_df["pnl_pct"]).prod() - 1.0)
    net_pct = net * 100.0

    if len(trade_df) >= 2:
        try:
            span_s = (trade_df["exit_time"].iloc[-1] - trade_df["entry_time"].iloc[0]).total_seconds()
            span_days = max(span_s / 86400.0, 1.0)
            trades_per_year = len(trade_df) / (span_days / 365.0)
        except Exception:
            trades_per_year = 1.0
        mean_ret = float(trade_df["pnl_pct"].mean())
        std_ret = float(trade_df["pnl_pct"].std(ddof=0))
        sharpe = (mean_ret / std_ret) * np.sqrt(max(trades_per_year, 1.0)) if std_ret > 0 else 0.0
    else:
        sharpe = 0.0

    win_rate = float((trade_df["pnl_pct"] > 0).mean())

    return {
        "trades": trades,
        "n_trades": len(trades),
        "net_return_pct": net_pct,
        "sharpe": float(sharpe),
        "win_rate": win_rate,
        "trade_df": trade_df,
    }
