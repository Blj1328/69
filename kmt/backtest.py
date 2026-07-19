"""Backtest engine.

Implements:
  - pending_signal: signal at bar i close -> execute at bar i+1 open (no look-ahead)
  - exit_mode: atr_spec | kinetic_trail | kinetic_atr | adaptive | asymmetry
  - short positions have tp = -inf (no fixed take-profit)
  - apply_cost on exit uses position["side"] (not negated)
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict
import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


@dataclass
class Position:
    side: int            # +1 long, -1 short
    entry: float         # raw entry price (after cost)
    entry_time: pd.Timestamp
    stop: float
    tp: float
    atr_at_entry: float
    bars_held: int = 0


def run_backtest(df: pd.DataFrame,
                 signal_col: str = "signal_lenient",
                 exit_mode: str = "kinetic_trail",
                 rc: Optional[RiskConfig] = None,
                 kc=None,
                 ) -> Dict:
    """Run a single-asset backtest.

    df must contain: open, high, low, close, atr, signal column, signal_regime
    Returns dict with trades list, equity curve, metrics.
    """
    rc = rc or RiskConfig()
    if kc is not None and kc.calib_price_dev is None:
        pass

    n = len(df)
    if n == 0:
        return {"trades": [], "equity": pd.Series(), "net_pct": 0.0, "sharpe": 0.0, "n_trades": 0}

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].fillna(0.0).values
    sigs = df[signal_col].values
    times = df.index

    # For kinetic_trail we need a "kinetic floor" — use EMA52 - 1.0*ATR (long) / EMA52 + 1.0*ATR (short)
    # as the kinetic baseline that trails.
    close_s = df["close"]
    ema52 = close_s.ewm(span=getattr(kc, "ema_period", 52) if kc else 52,
                        adjust=False, min_periods=10).mean().values
    ema52 = np.where(np.isnan(ema52), closes, ema52)

    pos: Optional[Position] = None
    trades: List[dict] = []
    equity = np.ones(n)
    peak = 1.0
    returns = np.zeros(n)

    pending_signal = 0  # signal latched from previous bar

    for i in range(n):
        # 1) Try exit on current bar (using current bar high/low) if in position
        if pos is not None:
            pos.bars_held += 1
            exit_price = None
            exit_reason = None
            if pos.side == 1:
                # Long: stop triggers if low <= stop
                if lows[i] <= pos.stop:
                    exit_price = pos.stop
                    exit_reason = "stop"
                elif pos.tp != -np.inf and highs[i] >= pos.tp:
                    exit_price = pos.tp
                    exit_reason = "tp"
                else:
                    # Update trailing stop based on exit_mode
                    new_stop = _update_stop(pos, ema52[i], atrs[i], exit_mode, rc, side=1)
                    if new_stop > pos.stop:
                        pos.stop = new_stop
            else:
                # Short: stop triggers if high >= stop
                if highs[i] >= pos.stop:
                    exit_price = pos.stop
                    exit_reason = "stop"
                elif pos.tp != -np.inf and lows[i] <= pos.tp:
                    exit_price = pos.tp
                    exit_reason = "tp"
                else:
                    new_stop = _update_stop(pos, ema52[i], atrs[i], exit_mode, rc, side=-1)
                    if new_stop < pos.stop:
                        pos.stop = new_stop

            # Time-based forced exit after 50 bars (avoid stale positions)
            if exit_price is None and pos.bars_held >= 50:
                exit_price = closes[i]
                exit_reason = "time"

            if exit_price is not None:
                exit_cost = apply_cost(exit_price, pos.side, rc, is_entry=False)
                gross_ret = (exit_cost - pos.entry) / pos.entry if pos.side == 1 else (pos.entry - exit_cost) / pos.entry
                # Apply returns to equity (compounding, full capital)
                eq_prev = equity[i - 1] if i > 0 else 1.0
                equity[i] = eq_prev * (1.0 + gross_ret)
                returns[i] = gross_ret
                trades.append({
                    "side": pos.side,
                    "entry_time": pos.entry_time,
                    "exit_time": times[i],
                    "entry": pos.entry,
                    "exit": exit_cost,
                    "raw_exit": exit_price,
                    "ret": gross_ret,
                    "reason": exit_reason,
                    "bars_held": pos.bars_held,
                })
                pos = None
            else:
                equity[i] = equity[i - 1] if i > 0 else 1.0
        else:
            equity[i] = equity[i - 1] if i > 0 else 1.0

        # 2) Pending signal from previous bar -> execute at current bar open
        if pos is None and pending_signal != 0 and i > 0:
            side = pending_signal
            entry_raw = opens[i]
            entry_cost = apply_cost(entry_raw, side, rc, is_entry=True)
            atr_v = atrs[i - 1] if atrs[i - 1] > 0 else (np.nanmean(atrs[max(0, i-20):i]) if i > 0 else 1.0)
            if not np.isfinite(atr_v) or atr_v <= 0:
                atr_v = entry_raw * 0.01
            stop = compute_stop(entry_raw, side, atr_v, rc)
            if exit_mode == "atr_spec":
                tp = compute_take_profit(entry_raw, side, atr_v, rc)
            else:
                # kinetic_trail and others: no fixed TP for either side per spec
                # (shorts always have tp = -inf)
                tp = -np.inf if side == -1 else compute_take_profit(entry_raw, side, atr_v, rc)
                if exit_mode == "kinetic_trail":
                    # long uses kinetic floor trail, no fixed TP
                    tp = -np.inf
            pos = Position(side=side, entry=entry_cost, entry_time=times[i],
                           stop=stop, tp=tp, atr_at_entry=atr_v)
            pending_signal = 0

        # 3) Latch new signal for next-bar execution
        if pos is None and pending_signal == 0 and sigs[i] != 0:
            pending_signal = int(sigs[i])

    # Force-close any open position at the end
    if pos is not None:
        exit_cost = apply_cost(closes[-1], pos.side, rc, is_entry=False)
        gross_ret = (exit_cost - pos.entry) / pos.entry if pos.side == 1 else (pos.entry - exit_cost) / pos.entry
        equity[-1] = equity[-2] * (1.0 + gross_ret)
        returns[-1] = gross_ret
        trades.append({
            "side": pos.side,
            "entry_time": pos.entry_time,
            "exit_time": times[-1],
            "entry": pos.entry,
            "exit": exit_cost,
            "raw_exit": closes[-1],
            "ret": gross_ret,
            "reason": "end",
            "bars_held": pos.bars_held,
        })

    eq = pd.Series(equity, index=df.index)
    rets = pd.Series(returns, index=df.index)
    net_pct = (eq.iloc[-1] - 1.0) * 100.0 if len(eq) else 0.0
    # Sharpe (annualized): use per-bar returns
    if rets.std() > 0:
        # assume 4h bars -> 6 per day -> 2190 per year
        bars_per_year = 2190
        sharpe = float(rets.mean() / rets.std() * np.sqrt(bars_per_year))
    else:
        sharpe = 0.0
    return {
        "trades": trades,
        "equity": eq,
        "returns": rets,
        "net_pct": float(net_pct),
        "sharpe": float(sharpe),
        "n_trades": len(trades),
    }


def _update_stop(pos: Position, ema52: float, atr_v: float,
                 exit_mode: str, rc: RiskConfig, side: int) -> float:
    """Return new stop price for trailing modes."""
    if exit_mode == "atr_spec":
        # Fixed stop, no trailing
        return pos.stop
    if exit_mode == "kinetic_trail":
        # Kinetic baseline trail: long stop = max(prev_stop, ema52 - 1.0*ATR)
        #                          short stop = min(prev_stop, ema52 + 1.0*ATR)
        if side == 1:
            return max(pos.stop, ema52 - 1.0 * atr_v)
        else:
            return min(pos.stop, ema52 + 1.0 * atr_v)
    if exit_mode == "kinetic_atr":
        # Tighter ATR trailing: long stop = max(prev_stop, close - 1.5*ATR)
        # We don't have close here, use ema52 as proxy
        if side == 1:
            return max(pos.stop, ema52 - 1.5 * atr_v)
        else:
            return min(pos.stop, ema52 + 1.5 * atr_v)
    if exit_mode == "adaptive":
        # Wider trail in low-ADX regime (use 1.5*ATR), tighter in high-ADX (1.0*ATR)
        # Simplified: use 1.25*ATR
        if side == 1:
            return max(pos.stop, ema52 - 1.25 * atr_v)
        else:
            return min(pos.stop, ema52 + 1.25 * atr_v)
    if exit_mode == "asymmetry":
        # Long: trail looser (1.5*ATR); Short: trail tighter (0.75*ATR) since short is the alpha
        if side == 1:
            return max(pos.stop, ema52 - 1.5 * atr_v)
        else:
            return min(pos.stop, ema52 + 0.75 * atr_v)
    return pos.stop
