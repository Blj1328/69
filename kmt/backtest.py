"""Backtest engine with pending_signal mechanism and exit modes."""
import numpy as np
import pandas as pd
from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


def backtest(
    df: pd.DataFrame,
    cfg: RiskConfig,
    exit_mode: str = "kinetic_trail",
    signal_col: str = "signal_lenient",
    side_filter: str = None,
) -> dict:
    """Backtest with pending signal mechanism (signal at bar i close -> entry at bar i+1 open).
    exit_mode:
      - atr_spec: fixed 1.5 ATR stop + 3 ATR TP
      - kinetic_trail: ATR chandelier trail + kinetic baseline (DIF) soft exit, no fixed TP
      - kinetic_atr / adaptive / asymmetry: aliases of kinetic_trail for control (validated ineffective)
    Anti-lookahead: pending signal at bar i, fill at bar i+1 open.
    Short no-TP uses tp=-np.inf (NOT +inf, which would make low<=+inf always true -> instant exit).
    Exit apply_cost passes position['side'] WITHOUT negation.
    """
    df = df.reset_index(drop=True)
    n = len(df)
    trades = []
    position = None
    pending = None
    i = 1
    while i < n:
        bar = df.iloc[i]
        # 1. Fill pending at current bar open
        if position is None and pending is not None:
            atr_val = bar["atr"]
            if np.isnan(atr_val) or atr_val <= 0:
                pending = None
            else:
                side = pending["side"]
                entry_raw = bar["open"]
                entry = apply_cost(entry_raw, side, cfg, is_entry=True)
                if exit_mode == "atr_spec":
                    # ATR-spec: fixed 1.5 ATR stop + 3 ATR TP
                    stop = compute_stop(entry_raw, side, atr_val, cfg)
                    tp = compute_take_profit(entry_raw, side, atr_val, cfg)
                else:
                    # kinetic_trail: initial stop = EMA52 (the kinetic baseline) at signal bar.
                    # NO ATR-based initial stop. Trail EMA52 favorably only.
                    signal_bar = df.iloc[i - 1]
                    ema52_signal = signal_bar["ema52"]
                    if np.isnan(ema52_signal):
                        pending = None
                        i += 1
                        continue
                    stop = ema52_signal
                    # SHORT tp = -inf (low <= -inf is False, never hit)
                    # LONG  tp = +inf (high >= +inf is False, never hit)
                    tp = np.inf if side == 1 else -np.inf
                # kinetic baseline: dif at signal bar (bar i-1, the bar that generated the signal)
                signal_bar = df.iloc[i - 1]
                kinetic_baseline = signal_bar["dif"]
                position = {
                    "side": side,
                    "entry": entry,
                    "entry_raw": entry_raw,
                    "stop": stop,
                    "tp": tp,
                    "entry_bar": i,
                    "kinetic_baseline": kinetic_baseline,
                    "bars_held": 0,
                    "kinetic_exit": False,
                }
                pending = None

        # 2. Check exit if in position
        if position is not None:
            position["bars_held"] += 1
            side = position["side"]
            high = bar["high"]
            low = bar["low"]
            close = bar["close"]
            atr_val = bar["atr"] if not np.isnan(bar["atr"]) else 0.0

            # Update trailing stop for kinetic modes
            # Pure kinetic_trail: trail EMA52 (the kinetic baseline) with inertia.
            # NO ATR floor (ATR floor = kinetic_atr, validated ineffective because it
            # destroys the kinetic baseline's inertia). NO DIF soft-exit (too twitchy).
            # EMA52 is the slow inertial kinetic line; stop trails it favorably only.
            if exit_mode != "atr_spec":
                ema52 = bar["ema52"]
                if side == 1:
                    if not np.isnan(ema52) and ema52 > position["stop"]:
                        position["stop"] = ema52
                else:
                    if not np.isnan(ema52) and (position["stop"] != position["stop"] or ema52 < position["stop"]):
                        position["stop"] = ema52

            exit_price = None
            exit_reason = None
            # Pure kinetic_trail: stop hit (EMA52 trail) OR tp hit (atr_spec only).
            # kinetic_exit flag is no longer set (removed DIF soft-exit), but kept for safety.
            if side == 1:
                if low <= position["stop"]:
                    exit_price = position["stop"]
                    exit_reason = "stop"
                elif high >= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
            else:
                if high >= position["stop"]:
                    exit_price = position["stop"]
                    exit_reason = "stop"
                elif low <= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"

            if exit_price is not None:
                # EXIT apply_cost: pass position['side'] WITHOUT negation
                exit_eff = apply_cost(exit_price, position["side"], cfg, is_entry=False)
                pnl = (exit_eff - position["entry"]) * side
                ret = pnl / position["entry"]
                trades.append({
                    "entry_bar": position["entry_bar"],
                    "exit_bar": i,
                    "side": side,
                    "entry": position["entry"],
                    "exit": exit_eff,
                    "pnl": pnl,
                    "ret": ret,
                    "reason": exit_reason,
                    "bars_held": position["bars_held"],
                    "entry_time": df.iloc[position["entry_bar"]]["open_time"],
                    "exit_time": df.iloc[i]["open_time"],
                })
                position = None

        # 3. Generate pending signal from current bar (for next bar open fill)
        if position is None and pending is None:
            sig = int(bar[signal_col]) if not np.isnan(bar[signal_col]) else 0
            if side_filter == "long" and sig < 0:
                sig = 0
            if side_filter == "short" and sig > 0:
                sig = 0
            if sig != 0:
                pending = {"side": int(sig)}

        i += 1

    # Close any remaining position at last bar close
    if position is not None:
        last_close = df.iloc[-1]["close"]
        exit_eff = apply_cost(last_close, position["side"], cfg, is_entry=False)
        pnl = (exit_eff - position["entry"]) * position["side"]
        ret = pnl / position["entry"]
        trades.append({
            "entry_bar": position["entry_bar"],
            "exit_bar": n - 1,
            "side": position["side"],
            "entry": position["entry"],
            "exit": exit_eff,
            "pnl": pnl,
            "ret": ret,
            "reason": "eod",
            "bars_held": position["bars_held"],
            "entry_time": df.iloc[position["entry_bar"]]["open_time"],
            "exit_time": df.iloc[-1]["open_time"],
        })

    # Equity curve
    equity = [1.0]
    for t in trades:
        equity.append(equity[-1] * (1 + t["ret"]))
    return {"trades": trades, "equity": equity}


def summarize(result: dict, period_months: int = 6) -> dict:
    """Compute summary stats. Sharpe annualized via trade count over the period."""
    trades = result["trades"]
    equity = result["equity"]
    if not trades:
        return {
            "net_return": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "num_trades": 0,
            "max_dd": 0.0,
        }
    net = equity[-1] - 1.0
    rets = np.array([t["ret"] for t in trades])
    mean_ret = float(np.mean(rets))
    std_ret = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    n_trades = len(rets)
    # annualization factor: trades per year = n_trades / (period_months/12)
    trades_per_year = n_trades / (period_months / 12.0) if period_months > 0 else n_trades
    sharpe = (mean_ret / std_ret * np.sqrt(trades_per_year)) if std_ret > 0 else 0.0
    win_rate = float(np.mean(rets > 0))
    # max drawdown from equity curve
    eq = np.array(equity)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0
    return {
        "net_return": float(net),
        "sharpe": float(sharpe),
        "win_rate": win_rate,
        "num_trades": n_trades,
        "max_dd": max_dd,
    }
