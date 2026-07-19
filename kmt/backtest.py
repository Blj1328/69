"""Backtest engine with pending-signal anti-look-ahead and multiple exit modes.

Key correctness points:
  * pending_signal: signal at bar i (close) -> entry at bar i+1 open (no look-ahead).
  * For shorts, tp is set to -np.inf (NOT +inf). Using +inf would make
    "low <= +inf" always true and exit immediately at entry.
  * apply_cost on exit uses position["side"] directly (not negated), because
    apply_cost itself decides buy vs sell from (side==1)==is_entry.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict
import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


VALID_EXIT_MODES = {"atr_spec", "kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"}


def _trail_update_long(stop: float, ema52_i: float, atr_i: float, init_stop: float) -> float:
    """Kinetic trail for long: stop = max(prev_stop, ema52 - 1.5*ATR), never below init stop.

    Buffer = 1.5*ATR (matches initial stop distance) so the trail starts AT init_stop
    when ema52 ~= entry (required by zero_axis cond1). Tighter buffers like 0.5*ATR
    would immediately tighten the stop below init_stop at entry, causing premature exits.
    """
    if np.isnan(ema52_i) or np.isnan(atr_i) or atr_i <= 0:
        return stop
    new_stop = ema52_i - 1.5 * atr_i
    return max(stop, new_stop, init_stop)


def _trail_update_short(stop: float, ema52_i: float, atr_i: float, init_stop: float) -> float:
    """Kinetic trail for short: stop = min(prev_stop, ema52 + 1.5*ATR), never above init stop."""
    if np.isnan(ema52_i) or np.isnan(atr_i) or atr_i <= 0:
        return stop
    new_stop = ema52_i + 1.5 * atr_i
    return min(stop, new_stop, init_stop)


def backtest(df_signals: pd.DataFrame, risk_cfg: Optional[RiskConfig] = None,
             exit_mode: str = "kinetic_trail", initial_capital: float = 100000.0,
             verbose: bool = False) -> Dict:
    """Walk through signals and simulate trades.

    df_signals must contain: open_time, open, high, low, close, signal, atr,
        ema52 (only required for kinetic_trail).

    Returns: dict with trades list, final_equity, return_pct, n_trades, equity_curve (per-bar).
    """
    if risk_cfg is None:
        risk_cfg = RiskConfig()
    if exit_mode not in VALID_EXIT_MODES:
        raise ValueError(f"Unknown exit_mode: {exit_mode}")

    df = df_signals.copy().reset_index(drop=True)
    n = len(df)
    if n < 5:
        return {"trades": [], "final_equity": initial_capital, "return_pct": 0.0,
                "n_trades": 0, "equity_curve": np.full(n, initial_capital)}

    required = ["open", "high", "low", "close", "signal", "atr"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    has_ema52 = "ema52" in df.columns
    op = df["open"].values
    hi = df["high"].values
    lo = df["low"].values
    cl = df["close"].values
    sig = df["signal"].values.astype(int)
    atr = df["atr"].values
    ema52 = df["ema52"].values if has_ema52 else None

    # equity curve sampled per bar
    equity_curve = np.full(n, initial_capital, dtype=float)
    trades: List[Dict] = []
    position: Optional[Dict] = None
    equity = initial_capital

    for i in range(n):
        # ---- exit checks (only for bars after entry bar) ----
        if position is not None and i > position["entry_idx"]:
            side = position["side"]
            cur_stop = position["stop"]
            cur_tp = position["tp"]
            high_i = hi[i]; low_i = lo[i]; close_i = cl[i]

            # Update trailing stop for kinetic modes
            if exit_mode in ("kinetic_trail", "kinetic_atr") and ema52 is not None:
                atr_i = atr[i]
                ema_i = ema52[i]
                if side == 1:
                    cur_stop = _trail_update_long(cur_stop, ema_i, atr_i, position["init_stop"])
                else:
                    cur_stop = _trail_update_short(cur_stop, ema_i, atr_i, position["init_stop"])
                position["stop"] = cur_stop

            # Check exit
            exit_price = None
            exit_reason = None
            if side == 1 and low_i <= cur_stop:
                exit_price = cur_stop
                exit_reason = "stop"
            elif side == -1 and high_i >= cur_stop:
                exit_price = cur_stop
                exit_reason = "stop"
            elif cur_tp is not None and not (np.isinf(cur_tp)):
                if side == 1 and high_i >= cur_tp:
                    exit_price = cur_tp
                    exit_reason = "tp"
                elif side == -1 and low_i <= cur_tp:
                    exit_price = cur_tp
                    exit_reason = "tp"

            if exit_price is not None:
                entry_cost = apply_cost(position["entry_price"], side, risk_cfg, is_entry=True)
                exit_proceeds = apply_cost(exit_price, side, risk_cfg, is_entry=False)
                # pnl_pct relative to entry_cost
                pnl_pct = side * (exit_proceeds - entry_cost) / entry_cost
                equity *= (1.0 + pnl_pct)
                trades.append({
                    "entry_idx": position["entry_idx"],
                    "exit_idx": i,
                    "side": side,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "entry_cost": entry_cost,
                    "exit_proceeds": exit_proceeds,
                    "pnl_pct": pnl_pct,
                    "reason": exit_reason,
                    "bars_held": i - position["entry_idx"],
                    "entry_time": position["entry_time"],
                })
                position = None

        # ---- entry checks (signal at bar i -> entry at bar i+1 open) ----
        if position is None and i + 1 < n and sig[i] != 0:
            entry_idx = i + 1
            entry_price = op[entry_idx]
            atr_value = atr[i]   # atr at signal bar (closed), no look-ahead
            side = int(sig[i])
            if np.isnan(atr_value) or atr_value <= 0:
                # skip if no valid ATR yet
                pass
            else:
                stop = compute_stop(entry_price, side, atr_value, risk_cfg)
                init_stop = stop
                if exit_mode == "atr_spec":
                    tp = compute_take_profit(entry_price, side, atr_value, risk_cfg)
                    # SHORTS HAVE NO TP in atr_spec (set to -inf, NOT +inf!)
                    if side == -1:
                        tp = -np.inf
                else:
                    # kinetic modes: no fixed TP (None means no TP check at all)
                    tp = None
                position = {
                    "entry_idx": entry_idx,
                    "entry_time": df.loc[entry_idx, "open_time"] if "open_time" in df.columns else entry_idx,
                    "entry_price": entry_price,
                    "side": side,
                    "stop": stop,
                    "init_stop": init_stop,
                    "tp": tp,
                }

        equity_curve[i] = equity

    # Close any open position at the final bar's close
    if position is not None:
        last_idx = n - 1
        close_price = cl[last_idx]
        side = position["side"]
        entry_cost = apply_cost(position["entry_price"], side, risk_cfg, is_entry=True)
        exit_proceeds = apply_cost(close_price, side, risk_cfg, is_entry=False)
        pnl_pct = side * (exit_proceeds - entry_cost) / entry_cost
        equity *= (1.0 + pnl_pct)
        equity_curve[last_idx] = equity
        trades.append({
            "entry_idx": position["entry_idx"],
            "exit_idx": last_idx,
            "side": side,
            "entry_price": position["entry_price"],
            "exit_price": close_price,
            "entry_cost": entry_cost,
            "exit_proceeds": exit_proceeds,
            "pnl_pct": pnl_pct,
            "reason": "eod",
            "bars_held": last_idx - position["entry_idx"],
            "entry_time": position["entry_time"],
        })

    return_pct = (equity - initial_capital) / initial_capital * 100.0
    return {
        "trades": trades,
        "final_equity": equity,
        "return_pct": return_pct,
        "n_trades": len(trades),
        "equity_curve": equity_curve,
    }


def compute_sharpe(trades: List[Dict], period_days: float) -> float:
    """Trade-based annualized Sharpe ratio.
    Sharpe = mean(pnl_pct) / std(pnl_pct) * sqrt(trades_per_year)
    where trades_per_year = n_trades / years_in_period
    """
    if not trades:
        return 0.0
    pnls = np.array([t["pnl_pct"] for t in trades])
    if len(pnls) < 2:
        return 0.0
    mean = pnls.mean()
    std = pnls.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    years = max(period_days / 365.0, 1e-6)
    trades_per_year = len(pnls) / years
    return float(mean / std * np.sqrt(trades_per_year))
