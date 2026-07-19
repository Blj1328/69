"""Backtest engine with pending-signal (next-bar entry) to prevent lookahead."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


@dataclass
class Trade:
    side: int
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    raw_pnl_pct: float  # before cost
    net_pnl_pct: float  # after cost
    exit_reason: str
    atr_at_entry: float
    bars_held: int = 0


def _latest_kinetic_baseline3(high: np.ndarray, low: np.ndarray, i: int, side: int,
                              max_lookback: int = 30) -> Optional[float]:
    """Song Jianyi 0号K线 / 3号K线 anchored 动能底线 (price-action).

    Long  0号K线 at j: high[j] < high[j-1] AND high[j-1] >= high[j-2] AND high[j-2] >= high[j-3]
                     (3 prior bars trending up, current bar fails to make new high)
                     baseline = low[j-3]  (3号K线 low)
    Short 0号K线 at j: low[j] > low[j-1] AND low[j-1] <= low[j-2] AND low[j-2] <= low[j-3]
                     baseline = high[j-3] (3号K线 high)
    Search backward from i; return the baseline of the MOST RECENT valid 0号K线 (or None).
    Bounded to last `max_lookback` bars to avoid stale baselines.
    """
    if i < 3:
        return None
    start = max(3, i - max_lookback + 1)
    for j in range(i, start - 1, -1):
        if j < 3:
            break
        if side == 1:
            if (high[j] < high[j - 1]
                    and high[j - 1] >= high[j - 2]
                    and high[j - 2] >= high[j - 3]):
                return float(low[j - 3])
        else:
            if (low[j] > low[j - 1]
                    and low[j - 1] <= low[j - 2]
                    and low[j - 2] <= low[j - 3]):
                return float(high[j - 3])
    return None


def backtest(df: pd.DataFrame, cfg: RiskConfig, exit_mode: str = "kinetic_trail",
             signal_col: str = "signal_lenient") -> List[Trade]:
    """Run backtest with pending-signal next-bar entry.

    exit_mode:
      atr_spec          : 1.5ATR stop + 3ATR take-profit
      kinetic_trail     : proxy trail (ema52 ∓ 0.5ATR) once price advances 1ATR; no fixed TP
      kinetic_baseline3 : Song Jianyi 3号K线.low/.high anchored trail (ratchet only); no fixed TP
      kinetic_atr       : kinetic_trail with ATR floor (validated weaker, kept for compare)
      adaptive          : atr_spec if adx>25 else kinetic_trail (kept for compare)
      asymmetry          : long tp 3ATR, short no tp (kept for compare)
    Short tp = -inf (so open<=tp never true), long tp = +inf when no TP.
    """
    if "atr" not in df.columns:
        raise ValueError("df needs atr column; run indicators.compute_all / generate_signals first")
    if signal_col not in df.columns:
        raise ValueError(f"signal_col {signal_col} not in df")

    # Use numpy arrays for speed
    open_p = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    atr = df["atr"].values
    sig = df[signal_col].values
    times = df.index
    adx = df["adx"].values if "adx" in df.columns else np.full(len(df), 25.0)
    hist = df["hist"].values if "hist" in df.columns else np.zeros(len(df))
    ema52 = df["ema52"].values if "ema52" in df.columns else close.copy()

    n = len(df)
    trades: List[Trade] = []
    position: Optional[dict] = None
    pending: Optional[dict] = None  # signal fired at bar i, executes at bar i+1 open

    def open_position(i: int, side: int):
        entry_price = open_p[i]
        a = atr[i] if not np.isnan(atr[i]) else 0.0
        if a <= 0:
            return None
        stop = compute_stop(entry_price, side, a, cfg)
        if exit_mode == "atr_spec":
            tp = compute_take_profit(entry_price, side, a, cfg)
        elif exit_mode == "asymmetry":
            tp = entry_price + cfg.tp_atr_mult * a if side == 1 else -np.inf
        else:
            # kinetic_trail / kinetic_atr / adaptive: no fixed TP
            tp = entry_price + np.inf if side == 1 else -np.inf  # never hits TP by price level
        # CRITICAL: shorts no TP -> tp = -inf  (so open<=tp never true; only stop/kinetic exit triggers)
        return {
            "side": side,
            "entry_idx": i,
            "entry_time": times[i],
            "entry_price": entry_price,
            "stop": stop,
            "tp": tp,
            "atr_at_entry": a,
            "max_favorable": entry_price,
            "entry_price_eff": apply_cost(entry_price, side, cfg, is_entry=True),
            "mode": exit_mode if exit_mode != "adaptive" else ("atr_spec" if adx[i] > 25 else "kinetic_trail"),
        }

    for i in range(n):
        # 1) if we have a pending signal from bar i-1, execute at bar i open (only if flat)
        if pending is not None and position is None and not np.isnan(open_p[i]):
            pos = open_position(i, pending["side"])
            if pos is not None:
                position = pos
            pending = None

        # 2) manage open position against bar i high/low
        if position is not None:
            side = position["side"]
            # update trailing logic
            a_now = atr[i] if not np.isnan(atr[i]) else position["atr_at_entry"]
            if side == 1:
                position["max_favorable"] = max(position["max_favorable"], high[i])
            else:
                position["max_favorable"] = min(position["max_favorable"], low[i]) if position["max_favorable"] != position["entry_price"] else low[i]

            exit_price = None
            exit_reason = None

            # kinetic_trail: move stop to entry-0 (breakeven) once price advances 1 ATR;
            # then trail by kinetic baseline = EMA52 (move stop to max(prev stop, ema52 - 0.5ATR))
            if position["mode"] == "kinetic_trail" or position["mode"] == "kinetic_atr":
                favorable = (position["max_favorable"] - position["entry_price"]) if side == 1 else (position["entry_price"] - position["max_favorable"])
                if favorable >= position["atr_at_entry"]:
                    # advance stop to breakeven, then trail
                    if side == 1:
                        trail = ema52[i] - 0.5 * a_now if position["mode"] == "kinetic_trail" else position["entry_price"]
                        # kinetic_atr floor: never below entry - 1.0*ATR
                        if position["mode"] == "kinetic_atr":
                            trail = max(trail, position["entry_price"] - 1.0 * a_now)
                        new_stop = max(position["stop"], trail, position["entry_price"])
                    else:
                        trail = ema52[i] + 0.5 * a_now if position["mode"] == "kinetic_trail" else position["entry_price"]
                        if position["mode"] == "kinetic_atr":
                            trail = min(trail, position["entry_price"] + 1.0 * a_now)
                        new_stop = min(position["stop"], trail, position["entry_price"])
                    position["stop"] = new_stop

            # kinetic_baseline3: Song Jianyi 3号K线 anchored 动能底线 (ratchet only)
            #   long  stop -> max(prev_stop, 3号K线.low)   (only moves up)
            #   short stop -> min(prev_stop, 3号K线.high)  (only moves down)
            #   Initial ATR stop acts as safety net until first valid 0号K线 appears.
            elif position["mode"] == "kinetic_baseline3":
                baseline = _latest_kinetic_baseline3(high, low, i, side)
                if baseline is not None:
                    if side == 1:
                        new_stop = max(position["stop"], baseline)
                    else:
                        new_stop = min(position["stop"], baseline)
                    position["stop"] = new_stop

            # kinetic_trail / kinetic_baseline3 also have a MACD-reversal exit: opposite HIST turn => exit
            kinetic_macd_exit = False
            if position["mode"] in ("kinetic_trail", "kinetic_atr", "kinetic_baseline3"):
                # MACD HIST sign change opposite to position => exit (kinetic baseline)
                if side == 1 and hist[i] < 0 and (i > 0 and hist[i-1] >= 0):
                    kinetic_macd_exit = True
                if side == -1 and hist[i] > 0 and (i > 0 and hist[i-1] <= 0):
                    kinetic_macd_exit = True

            # check stop hit
            if side == 1 and low[i] <= position["stop"]:
                exit_price = position["stop"]
                exit_reason = "stop"
            elif side == -1 and high[i] >= position["stop"]:
                exit_price = position["stop"]
                exit_reason = "stop"
            # check TP hit (for atr_spec / asymmetry long)
            elif position["tp"] != -np.inf and position["tp"] != np.inf and exit_price is None:
                if side == 1 and high[i] >= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
                elif side == -1 and position["tp"] != -np.inf and low[i] <= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
            elif kinetic_macd_exit and exit_price is None:
                exit_price = close[i]
                exit_reason = "kinetic_macd"

            if exit_price is not None:
                exit_price_eff = apply_cost(exit_price, side, cfg, is_entry=False)
                if side == 1:
                    raw_pnl = (exit_price - position["entry_price"]) / position["entry_price"]
                    net_pnl = (exit_price_eff - position["entry_price_eff"]) / position["entry_price_eff"]
                else:
                    raw_pnl = (position["entry_price"] - exit_price) / position["entry_price"]
                    net_pnl = (position["entry_price_eff"] - exit_price_eff) / position["entry_price_eff"]
                trades.append(Trade(
                    side=side,
                    entry_time=position["entry_time"],
                    entry_price=position["entry_price"],
                    exit_time=times[i],
                    exit_price=exit_price,
                    raw_pnl_pct=raw_pnl,
                    net_pnl_pct=net_pnl,
                    exit_reason=exit_reason,
                    atr_at_entry=position["atr_at_entry"],
                    bars_held=i - position["entry_idx"],
                ))
                position = None

        # 3) fire pending signal at bar i close -> execute at bar i+1 open
        if position is None and pending is None and i + 1 < n and sig[i] != 0:
            pending = {"side": int(sig[i])}

    return trades


def summarize(trades: List[Trade], bars_total: int) -> dict:
    if not trades:
        return {"n_trades": 0, "net_pct": 0.0, "sharpe": 0.0, "win_rate": 0.0, "long_trades": 0, "short_trades": 0}
    rets = np.array([t.net_pnl_pct for t in trades])
    net = float(rets.sum())
    std = float(rets.std(ddof=1)) if len(rets) > 1 else 1e-9
    sharpe = float(rets.mean() / std * np.sqrt(len(rets))) if std > 0 else 0.0
    win = float((rets > 0).sum() / len(rets))
    long_n = sum(1 for t in trades if t.side == 1)
    short_n = sum(1 for t in trades if t.side == -1)
    return {
        "n_trades": len(trades),
        "net_pct": net * 100,
        "sharpe": sharpe,
        "win_rate": win,
        "long_trades": long_n,
        "short_trades": short_n,
    }
