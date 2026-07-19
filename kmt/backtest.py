"""Walk-forward backtest engine with pending-signal anti-lookahead entry.

Exit modes:
  atr_spec      : fixed 1.5*ATR stop + 3*ATR take-profit
  kinetic_trail : kinetic bottom-line (EMA52) trailing stop, NO fixed TP
                  long  -> stop = max(initial_hard_stop, ema52 - 0.5*atr)
                  short -> stop = min(initial_hard_stop, ema52 + 0.5*atr)
  kinetic_atr   : kinetic_trail but with ATR floor on the stop (validated ineffective, kept for repro)
  adaptive      : switch exit mode by ADX regime (kept for repro)
  asymmetry     : asymmetric stop/tp multipliers (kept for repro)

CRITICAL: short TP must be -inf (not +inf) so `price <= tp` is never true.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


@dataclass
class Trade:
    side: int
    entry_bar: int
    entry_price: float       # cost-adjusted entry
    exit_bar: int
    exit_price: float        # cost-adjusted exit
    raw_pnl_pct: float       # before cost
    net_pnl_pct: float       # after cost
    exit_reason: str


def _exit_levels(entry: float, side: int, atr_value: float, mode: str, cfg: RiskConfig):
    """Return (initial_stop, initial_tp). tp=+inf for long kinetic_trail, -inf for short."""
    hard_stop = compute_stop(entry, side, atr_value, cfg)
    if mode == "atr_spec":
        tp = compute_take_profit(entry, side, atr_value, cfg)
        return hard_stop, tp
    # kinetic_trail / kinetic_atr / adaptive / asymmetry -> no fixed TP
    if side == 1:
        return hard_stop, np.inf
    else:
        return hard_stop, -np.inf


def backtest(df: pd.DataFrame,
             mode: str = "kinetic_trail",
             rcfg: RiskConfig = None,
             signal_col: str = "signal_lenient",
             atr_floor_mult: float = 1.0,  # for kinetic_atr
             adx_threshold: float = 25.0,  # for adaptive
             asym_stop: float = 1.2, asym_tp: float = 4.0,  # for asymmetry
             ) -> List[Trade]:
    """Run backtest. Signal at bar i close -> pending -> fill at bar i+1 open."""
    if rcfg is None:
        rcfg = RiskConfig()
    df = df.reset_index(drop=True)
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    ema = df["ema52"].values if "ema52" in df.columns else None
    atr = df["atr"].values if "atr" in df.columns else None
    adx = df["adx"].values if "adx" in df.columns else None
    kbl = df["kinetic_bottom_long"].values if "kinetic_bottom_long" in df.columns else None
    kbs = df["kinetic_bottom_short"].values if "kinetic_bottom_short" in df.columns else None
    sigs = df[signal_col].values if signal_col in df.columns else np.zeros(n, dtype=int)

    trades: List[Trade] = []
    position = None       # dict: side, entry, stop, tp, entry_bar, atr_at_entry
    pending = None        # dict: side, atr_at_signal

    for i in range(n):
        # 1) fill pending signal at bar i open
        if pending is not None and position is None and i < n:
            raw_entry = opens[i]
            atr_val = pending["atr"]
            if not np.isfinite(raw_entry) or atr_val is None or not np.isfinite(atr_val) or atr_val <= 0:
                pending = None
            else:
                side = pending["side"]
                # effective mode for adaptive
                eff_mode = mode
                if mode == "adaptive" and adx is not None:
                    eff_mode = "atr_spec" if (adx[i] >= adx_threshold) else "kinetic_trail"
                if mode == "asymmetry":
                    # custom stop/tp
                    if side == 1:
                        stop = raw_entry - asym_stop * atr_val
                        tp = raw_entry + asym_tp * atr_val
                    else:
                        stop = raw_entry + asym_stop * atr_val
                        tp = raw_entry - asym_tp * atr_val
                else:
                    stop, tp = _exit_levels(raw_entry, side, atr_val, eff_mode, rcfg)
                entry_px = apply_cost(raw_entry, side, rcfg, is_entry=True)
                position = {
                    "side": side,
                    "entry": entry_px,
                    "raw_entry": raw_entry,
                    "stop": stop,
                    "tp": tp,
                    "entry_bar": i,
                    "atr_at_entry": atr_val,
                    "mode": eff_mode if mode == "adaptive" else mode,
                    "min_stop": stop if side == 1 else None,
                    "max_stop": stop if side == -1 else None,
                }
                pending = None

        # 2) check exit using current stop (set by previous bar's update)
        if position is not None:
            side = position["side"]
            stop = position["stop"]
            tp = position["tp"]
            exit_raw = None
            reason = None
            if side == 1:
                # long: if bar opens below stop (gap down) -> exit at open (realistic)
                if opens[i] <= stop:
                    exit_raw = opens[i]
                    reason = "stop_gap"
                elif lows[i] <= stop:
                    exit_raw = stop
                    reason = "stop"
                elif highs[i] >= tp:
                    exit_raw = tp
                    reason = "tp"
            else:
                # short: if bar opens above stop (gap up) -> exit at open (realistic)
                if opens[i] >= stop:
                    exit_raw = opens[i]
                    reason = "stop_gap"
                elif highs[i] >= stop:
                    exit_raw = stop
                    reason = "stop"
                elif lows[i] <= tp:
                    exit_raw = tp
                    reason = "tp"
            if exit_raw is not None:
                exit_px = apply_cost(exit_raw, side, rcfg, is_entry=False)
                if side == 1:
                    raw_pnl = (exit_raw - position["raw_entry"]) / position["raw_entry"]
                    net_pnl = (exit_px - position["entry"]) / position["entry"]
                else:
                    raw_pnl = (position["raw_entry"] - exit_raw) / position["raw_entry"]
                    net_pnl = (position["entry"] - exit_px) / position["entry"]
                trades.append(Trade(
                    side=side, entry_bar=position["entry_bar"], entry_price=position["entry"],
                    exit_bar=i, exit_price=exit_px, raw_pnl_pct=raw_pnl, net_pnl_pct=net_pnl,
                    exit_reason=reason,
                ))
                position = None

        # 3) update trailing stop for next bar (if still in position)
        if position is not None and atr is not None:
            side = position["side"]
            m = position["mode"]
            if m == "kinetic_3bar":
                # true 动能底线: ratchet to 3号K线 swing low (long) / high (short)
                if side == 1 and kbl is not None and np.isfinite(kbl[i]):
                    position["stop"] = max(position["stop"], float(kbl[i]))
                elif side == -1 and kbs is not None and np.isfinite(kbs[i]):
                    position["stop"] = min(position["stop"], float(kbs[i]))
            elif m in ("kinetic_trail", "kinetic_atr", "adaptive") or m == "asymmetry":
                buf = 0.5 * atr[i] if np.isfinite(atr[i]) else 0.0
                if m == "kinetic_atr":
                    # ATR floor: stop never looser than entry -/+ atr_floor_mult*ATR
                    if side == 1:
                        floor = position["raw_entry"] - atr_floor_mult * position["atr_at_entry"]
                        new_stop = max(position["stop"], ema[i] - buf, floor)
                    else:
                        floor = position["raw_entry"] + atr_floor_mult * position["atr_at_entry"]
                        new_stop = min(position["stop"], ema[i] + buf, floor)
                else:
                    if side == 1:
                        new_stop = max(position["stop"], ema[i] - buf)
                    else:
                        new_stop = min(position["stop"], ema[i] + buf)
                # only ratchet (never widen)
                if side == 1:
                    position["stop"] = max(position["stop"], new_stop)
                else:
                    position["stop"] = min(position["stop"], new_stop)

        # 4) at bar close, evaluate signal -> set pending for next bar
        if position is None and i < n - 1:
            s = int(sigs[i]) if np.isfinite(sigs[i]) else 0
            if s != 0 and atr is not None and np.isfinite(atr[i]) and atr[i] > 0:
                pending = {"side": s, "atr": float(atr[i])}

    return trades


def summarize(trades: List[Trade], periods: int = 0) -> Dict:
    if not trades:
        return {"n_trades": 0, "net_pnl": 0.0, "sharpe": 0.0, "win_rate": 0.0,
                "avg_pnl": 0.0, "max_dd": 0.0}
    pnls = np.array([t.net_pnl_pct for t in trades])
    equity = np.cumprod(1.0 + pnls)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    max_dd = float(dd.min()) if len(dd) else 0.0
    net = float(equity[-1] - 1.0) if len(equity) else 0.0
    mean = float(pnls.mean()) if len(pnls) else 0.0
    std = float(pnls.std(ddof=1)) if len(pnls) > 1 else 0.0
    sharpe = (mean / std) * np.sqrt(len(pnls)) if std > 0 else 0.0
    win = float((pnls > 0).mean()) if len(pnls) else 0.0
    return {
        "n_trades": len(trades),
        "net_pnl": net,
        "sharpe": float(sharpe),
        "win_rate": win,
        "avg_pnl": mean,
        "max_dd": max_dd,
    }
