"""Backtest engine with pending-signal mechanism and multiple exit modes.

Spec:
  - pending_signal: signal bar i close -> place order -> bar i+1 open fills
    (no look-ahead)
  - exit_mode: atr_spec | kinetic_trail | kinetic_atr | adaptive | asymmetry
      * atr_spec: fixed 1.5*ATR stop + 3*ATR take-profit
      * kinetic_trail: kinetic bottom-line trailing stop, NO fixed take-profit
      * short position tp = -np.inf (so take-profit never triggers prematurely)
  - apply_cost on exit uses position['side'] (NOT inverted)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


ExitMode = Literal["atr_spec", "kinetic_trail", "kinetic_real", "kinetic_atr", "adaptive", "asymmetry"]


@dataclass
class BacktestConfig:
    exit_mode: ExitMode = "kinetic_trail"
    initial_capital: float = 100_000.0
    position_size_pct: float = 1.0   # fraction of equity per trade
    allow_short: bool = True
    # kinetic_trail: trail the kinetic bottom-line EMA as stop
    kinetic_trail_atr_mult: float = 1.0


def _kinetic_bottom_line(df: pd.DataFrame, side: int, entry_idx: int) -> pd.Series:
    """Kinetic bottom-line for trailing stop:
       For long: max(EMA52, prior swing low) approximated by EMA52 - k*ATR.
       For short: min(EMA52, prior swing high) approximated by EMA52 + k*ATR.
    Simplified spec: kinetic bottom line = EMA52 shifted by side*0.5*ATR
    """
    ema = df["ema52"]
    atr = df["atr"]
    if side == 1:
        return ema - 0.5 * atr
    else:
        return ema + 0.5 * atr


def run(df: pd.DataFrame, cfg: BacktestConfig, risk_cfg: RiskConfig) -> dict:
    """Run a single-asset backtest.

    df must contain at least: open_time, close_time, open, high, low, close,
    atr, ema52, signal, signal_lenient. We use signal_lenient for entries
    (lenient baseline) unless signal column is preferred by caller.

    Returns dict with trades list, equity curve, stats.
    """
    if len(df) < 60:
        return _empty_result()

    # Use lenient signal by default (the baseline spec uses lenient)
    sig_col = "signal_lenient" if "signal_lenient" in df.columns else "signal"

    equity = cfg.initial_capital
    cash = equity
    position = None  # dict: {side, entry_price, entry_idx, stop, tp, size, kinetic_ref}
    trades = []
    equity_curve = []
    n = len(df)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    emas = df["ema52"].values
    sigs = df[sig_col].values
    open_times = df["open_time"].values

    # Real 0号/3号K线 kinetic bottom lines (precomputed in compute_all)
    kbl_long = df["kinetic_bl_long"].values if "kinetic_bl_long" in df.columns else np.full(n, np.nan)
    kbl_short = df["kinetic_bl_short"].values if "kinetic_bl_short" in df.columns else np.full(n, np.nan)

    pending = None  # (side, signal_idx) - to fill at next bar open

    for i in range(n):
        # 1) Fill pending order at this bar's open
        if pending is not None and position is None:
            side, sig_idx = pending
            entry_price_raw = opens[i]
            atr_at_fill = atrs[i]
            if not np.isfinite(entry_price_raw) or not np.isfinite(atr_at_fill) or atr_at_fill <= 0:
                pending = None
            else:
                entry_price = apply_cost(entry_price_raw, side, risk_cfg, is_entry=True)
                stop = compute_stop(entry_price, side, atr_at_fill, risk_cfg)
                if cfg.exit_mode == "atr_spec":
                    tp = compute_take_profit(entry_price, side, atr_at_fill, risk_cfg)
                else:
                    # kinetic_trail / others: no fixed TP; for short use -inf
                    tp = np.inf if side == 1 else -np.inf
                # For kinetic_real: initialize stop from real 0号/3号 bottom line,
                # but ONLY if it's a valid support (below entry for long / above for short).
                # Otherwise fall back to ATR stop (already computed above).
                if cfg.exit_mode == "kinetic_real":
                    if side == 1 and np.isfinite(kbl_long[i]) and kbl_long[i] < entry_price:
                        stop = max(stop, kbl_long[i])  # tighter of ATR / kinetic BL
                    elif side == -1 and np.isfinite(kbl_short[i]) and kbl_short[i] > entry_price:
                        stop = min(stop, kbl_short[i])
                size = (cash * cfg.position_size_pct) / entry_price
                position = {
                    "side": side,
                    "entry_price": entry_price,
                    "entry_idx": i,
                    "stop": stop,
                    "tp": tp,
                    "size": size,
                    "kinetic_ref": _kinetic_bottom_line(df, side, i).values,
                }
                pending = None

        # 2) Manage open position: check stop / TP / trail
        if position is not None:
            side = position["side"]
            hi = highs[i]
            lo = lows[i]
            # Update kinetic trailing stop
            if cfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                kref = position["kinetic_ref"][i]
                if np.isfinite(kref):
                    if side == 1:
                        # trail stop upward using max(prev stop, kref - trail_mult*ATR)
                        new_stop = max(position["stop"], kref - cfg.kinetic_trail_atr_mult * atrs[i])
                        position["stop"] = new_stop
                    else:
                        new_stop = min(position["stop"], kref + cfg.kinetic_trail_atr_mult * atrs[i])
                        position["stop"] = new_stop
            elif cfg.exit_mode == "kinetic_real":
                # Ratchet the real 0号/3号 kinetic bottom line (favorable direction only).
                # The bottom line is only a valid support if it's below current close (long)
                # or above current close (short). Skip otherwise.
                if side == 1 and np.isfinite(kbl_long[i]) and kbl_long[i] < closes[i]:
                    if kbl_long[i] > position["stop"]:
                        position["stop"] = kbl_long[i]
                elif side == -1 and np.isfinite(kbl_short[i]) and kbl_short[i] > closes[i]:
                    if kbl_short[i] < position["stop"]:
                        position["stop"] = kbl_short[i]

            # Trigger check
            # For kinetic_real: theory says "use CLOSE price to judge, not intraday".
            # So we exit at the bar's close when close breaks the bottom line (more
            # conservative, avoids false intraday breakouts).
            exit_price = None
            if cfg.exit_mode == "kinetic_real":
                if side == 1:
                    if closes[i] < position["stop"]:
                        exit_price = closes[i]
                else:
                    if closes[i] > position["stop"]:
                        exit_price = closes[i]
            else:
                if side == 1:
                    if lo <= position["stop"]:
                        exit_price = position["stop"]
                    elif position["tp"] != np.inf and hi >= position["tp"]:
                        exit_price = position["tp"]
                else:
                    if hi >= position["stop"]:
                        exit_price = position["stop"]
                    elif position["tp"] != -np.inf and lo <= position["tp"]:
                        exit_price = position["tp"]

            if exit_price is not None:
                exit_price_net = apply_cost(exit_price, side, risk_cfg, is_entry=False)
                pnl = (exit_price_net - position["entry_price"]) * position["size"] * side
                cash += pnl
                trades.append({
                    "side": side,
                    "entry_time": open_times[position["entry_idx"]],
                    "exit_time": open_times[i],
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price_net,
                    "pnl": pnl,
                    "bars_held": i - position["entry_idx"],
                })
                position = None

        # 3) Generate new pending signal at bar close (fill at next bar open)
        if position is None and pending is None and i + 1 < n:
            s = int(sigs[i])
            if s != 0:
                if s == -1 and not cfg.allow_short:
                    pass
                else:
                    pending = (s, i)

        # 4) Equity mark-to-market
        if position is not None:
            side = position["side"]
            unreal = (closes[i] - position["entry_price"]) * position["size"] * side
            equity = cash + unreal
        else:
            equity = cash
        equity_curve.append(equity)

    # Close any open position at last close
    if position is not None:
        side = position["side"]
        exit_price_raw = closes[-1]
        exit_price_net = apply_cost(exit_price_raw, side, risk_cfg, is_entry=False)
        pnl = (exit_price_net - position["entry_price"]) * position["size"] * side
        cash += pnl
        trades.append({
            "side": side,
            "entry_time": open_times[position["entry_idx"]],
            "exit_time": open_times[-1],
            "entry_price": position["entry_price"],
            "exit_price": exit_price_net,
            "pnl": pnl,
            "bars_held": n - 1 - position["entry_idx"],
        })
        equity = cash
        equity_curve[-1] = equity

    return _summarize(trades, equity_curve, cfg.initial_capital)


def _summarize(trades: list, equity_curve: list, initial: float) -> dict:
    eq = np.array(equity_curve, dtype=float)
    if len(eq) == 0:
        return _empty_result()
    final = eq[-1]
    net_pct = (final - initial) / initial * 100.0
    # Sharpe on bar returns
    rets = np.diff(eq) / eq[:-1]
    if len(rets) > 1 and rets.std() > 0:
        sharpe = float(np.sqrt(252 * 6) * rets.mean() / rets.std())  # 4h bars ~6 per day
    else:
        sharpe = 0.0
    # Max drawdown
    cummax = np.maximum.accumulate(eq)
    dd = (eq - cummax) / cummax
    max_dd = float(dd.min() * 100) if len(dd) > 0 else 0.0
    wins = [t for t in trades if t["pnl"] > 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    return {
        "initial": initial,
        "final": final,
        "net_pct": net_pct,
        "sharpe": sharpe,
        "max_dd_pct": max_dd,
        "n_trades": len(trades),
        "win_rate": win_rate,
        "trades": trades,
        "equity_curve": eq.tolist(),
    }


def _empty_result() -> dict:
    return {
        "initial": 100_000.0,
        "final": 100_000.0,
        "net_pct": 0.0,
        "sharpe": 0.0,
        "max_dd_pct": 0.0,
        "n_trades": 0,
        "win_rate": 0.0,
        "trades": [],
        "equity_curve": [100_000.0],
    }
