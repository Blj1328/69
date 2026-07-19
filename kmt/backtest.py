"""Backtest engine with pending_signal mechanism and multiple exit modes.

Anti-lookahead: signal at bar i close -> pending entry at bar i+1 open.
Concordance aligned via close_time in signals.py.
Short TP = -inf (critical: using +inf would make `open <= inf` always true -> instant exit).
Exit apply_cost uses position['side'] (not negated).
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


def backtest(
    df: pd.DataFrame,
    cfg,
    risk_cfg: RiskConfig,
    exit_mode: str = "kinetic_trail",
    signal_col: str = "signal_lenient",
    higher_dfs=None,
) -> pd.DataFrame:
    """Run backtest.

    exit_mode:
      - atr_spec       : fixed 1.5 ATR stop + 3 ATR TP (shorts: no TP, tp=-inf)
      - kinetic_trail  : kinetic bottom-line (EMA52) trailing stop, no fixed TP
      - kinetic_atr    : kinetic bottom-line with ATR floor
      - adaptive       : kinetic_trail with regime-aware (already in signals)
      - asymmetry      : asymmetric ATR stop for entry, kinetic trail after
    """
    df = df.copy().reset_index(drop=True)
    required = ["open", "high", "low", "close", "atr", "ema52", signal_col]
    if exit_mode == "kinetic_3k":
        required += ["kinetic_bl_long", "kinetic_bl_short"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"missing column: {col}")

    trades = []
    position = None
    pending = None
    n = len(df)

    for i in range(n):
        row = df.iloc[i]
        prev_row = df.iloc[i - 1] if i > 0 else None

        # --- Step A: update kinetic trail using prev_row data (already finalized) ---
        if (
            position is not None
            and prev_row is not None
            and not position.get("just_entered", False)
            and exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "kinetic_3k")
        ):
            prev_ema = prev_row["ema52"]
            prev_atr = prev_row["atr"]
            prev_close = prev_row["close"]
            if exit_mode == "kinetic_3k":
                # theory's 3号K线 extreme ratchet
                # constraint: stop must stay on correct side of market (prev close)
                prev_close = prev_row["close"]
                if position["side"] == 1:
                    new_stop = prev_row["kinetic_bl_long"]
                    # long: stop must be < current price and > current stop (ratchet up)
                    if (
                        not np.isnan(new_stop)
                        and new_stop < prev_close
                        and new_stop > position["stop"]
                    ):
                        position["stop"] = new_stop
                else:
                    new_stop = prev_row["kinetic_bl_short"]
                    # short: stop must be > current price and < current stop (ratchet down)
                    if (
                        not np.isnan(new_stop)
                        and new_stop > prev_close
                        and new_stop < position["stop"]
                    ):
                        position["stop"] = new_stop
            elif not np.isnan(prev_ema):
                if position["side"] == 1:
                    new_stop = prev_ema
                    if exit_mode == "kinetic_atr" and not np.isnan(prev_atr):
                        atr_floor = prev_close - risk_cfg.stop_atr_mult * prev_atr
                        new_stop = max(new_stop, atr_floor)
                    if new_stop > position["stop"]:
                        position["stop"] = new_stop
                else:  # short
                    new_stop = prev_ema
                    if exit_mode == "kinetic_atr" and not np.isnan(prev_atr):
                        atr_floor = prev_close + risk_cfg.stop_atr_mult * prev_atr
                        new_stop = min(new_stop, atr_floor)
                    if new_stop < position["stop"]:
                        position["stop"] = new_stop

        if position is not None and position.get("just_entered", False):
            position["just_entered"] = False

        # --- Step B: execute pending entry at bar i open ---
        if pending is not None and position is None:
            sig_bar = prev_row if prev_row is not None else row
            entry_price = row["open"]
            atr_val = sig_bar["atr"]
            if np.isnan(atr_val) or atr_val <= 0:
                atr_val = row["close"] * 0.01
            side = pending["side"]
            entry_net = apply_cost(entry_price, side, risk_cfg, is_entry=True)

            if exit_mode == "atr_spec":
                stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                tp = compute_take_profit(entry_price, side, atr_val, risk_cfg)
                if side == -1:
                    tp = -np.inf  # short has NO take profit
            elif exit_mode == "kinetic_3k":
                # theory's 3号K线 extreme as initial stop
                if side == 1:
                    bl = sig_bar["kinetic_bl_long"]
                else:
                    bl = sig_bar["kinetic_bl_short"]
                if not np.isnan(bl):
                    stop = bl
                    # ensure stop is on correct side; fallback to ATR stop if not
                    if side == 1 and stop >= entry_price:
                        stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                    if side == -1 and stop <= entry_price:
                        stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                else:
                    stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                tp = np.inf if side == 1 else -np.inf
            elif exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive"):
                # initial stop = kinetic bottom-line (EMA52 at signal bar)
                sig_ema = sig_bar["ema52"]
                if not np.isnan(sig_ema):
                    stop = sig_ema
                    # ensure stop is on correct side; fallback to ATR stop if not
                    if side == 1 and stop >= entry_price:
                        stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                    if side == -1 and stop <= entry_price:
                        stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                else:
                    stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                tp = np.inf if side == 1 else -np.inf
            elif exit_mode == "asymmetry":
                # ATR-based initial stop, kinetic trail after (handled in step A)
                stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                tp = np.inf if side == 1 else -np.inf
            else:
                stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                tp = compute_take_profit(entry_price, side, atr_val, risk_cfg)
                if side == -1:
                    tp = -np.inf

            position = {
                "side": side,
                "entry_idx": i,
                "entry_price": entry_price,
                "entry_net": entry_net,
                "stop": stop,
                "tp": tp,
                "just_entered": True,
            }
            pending = None

        # --- Step C: check exits on bar i ---
        if position is not None:
            exit_price = None
            exit_reason = None
            side = position["side"]
            stop = position["stop"]
            tp = position["tp"]

            if side == 1:
                # stop hit
                if not np.isnan(stop) and row["low"] <= stop:
                    exit_price = stop
                    exit_reason = "stop"
                # TP hit (only if not already stopped)
                elif not np.isinf(tp) and not np.isnan(tp) and row["high"] >= tp:
                    exit_price = tp
                    exit_reason = "tp"
            else:
                # short: stop is above
                if not np.isnan(stop) and row["high"] >= stop:
                    exit_price = stop
                    exit_reason = "stop"
                elif not np.isinf(tp) and not np.isnan(tp) and row["low"] <= tp:
                    # tp = -inf -> skipped
                    exit_price = tp
                    exit_reason = "tp"

            if exit_price is not None:
                exit_net = apply_cost(exit_price, side, risk_cfg, is_entry=False)
                ret_pct = (exit_net - position["entry_net"]) / position["entry_net"] * side
                trades.append({
                    "entry_idx": position["entry_idx"],
                    "exit_idx": i,
                    "side": side,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "entry_net": position["entry_net"],
                    "exit_net": exit_net,
                    "ret_pct": ret_pct,
                    "reason": exit_reason,
                })
                position = None

        # --- Step D: generate new pending at bar i close (for next bar open) ---
        if position is None and pending is None:
            sig = row[signal_col]
            if sig != 0 and not np.isnan(sig):
                pending = {"side": int(sig), "signal_idx": i}

    # close any open position at last bar
    if position is not None:
        last_close = df.iloc[-1]["close"]
        exit_net = apply_cost(last_close, position["side"], risk_cfg, is_entry=False)
        ret_pct = (exit_net - position["entry_net"]) / position["entry_net"] * position["side"]
        trades.append({
            "entry_idx": position["entry_idx"],
            "exit_idx": n - 1,
            "side": position["side"],
            "entry_price": position["entry_price"],
            "exit_price": last_close,
            "entry_net": position["entry_net"],
            "exit_net": exit_net,
            "ret_pct": ret_pct,
            "reason": "eod",
        })

    return pd.DataFrame(trades)
