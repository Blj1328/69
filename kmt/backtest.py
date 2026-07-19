"""Backtesting engine for KMT strategy.

Spec features:
- pending_signal: signal at bar i close -> pending -> bar i+1 open executes (anti-look-ahead)
- exit_mode: atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry / kinetic_bar3
  - atr_spec: fixed 1.5*ATR stop + 3*ATR take-profit
  - kinetic_trail: EMA(8)-based proxy for kinetic bottom-line (legacy baseline)
  - kinetic_bar3: theory-correct 动能底线 using 0号K线 detection + 3号K线 low/high
  - kinetic_atr: ATR trailing stop
  - adaptive / asymmetry: alternate trailing rules
- Short positions: tp = -np.inf (so long-only filter never trips on shorts;
  KEY: using +inf causes `open <= inf` always true -> entry immediately exits)
- Exit apply_cost passes position["side"] without negation
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"  # atr_spec|kinetic_trail|kinetic_atr|adaptive|asymmetry|kinetic_bar3
    position_size_pct: float = 1.0   # fraction of equity per position
    allow_short: bool = True
    allow_long: bool = True
    signal_column: str = "signal_lenient"
    bar3_trend_lookback: int = 3     # bars of consecutive up/down before 0号K线
    bar3_offset: int = 3             # bars back from 0号K线 to find Bar 3


def _kinetic_bottom_line(df: pd.DataFrame) -> pd.Series:
    """Legacy EMA(8)-based proxy for kinetic bottom-line (动能底线).

    Used by kinetic_trail exit_mode. This is a proxy; the theory-correct version
    is _bar3_anchors (used by kinetic_bar3 exit_mode).
    """
    short_ema_low = df["low"].ewm(span=8, adjust=False, min_periods=8).mean()
    short_ema_high = df["high"].ewm(span=8, adjust=False, min_periods=8).mean()
    return short_ema_low, short_ema_high


def _bar3_anchors(df: pd.DataFrame, trend_lookback: int = 3, offset: int = 3):
    """Detect 0号K线 and compute the Bar 3 anchor (theory-correct 动能底线).

    Per Song Jianyi KMT theory:
    - 0号K线 in UPTREND: after `trend_lookback` consecutive bars with higher highs,
      a bar whose high does NOT make a new high (vs previous bar).
    - 0号K线 in DOWNTREND: after `trend_lookback` consecutive bars with lower lows,
      a bar whose low does NOT make a new low.
    - Bar 3 = `offset` bars before the 0号K线.
      For long: Bar 3's LOW = uptrend kinetic bottom line.
      For short: Bar 3's HIGH = downtrend kinetic alert line.

    Returns two pd.Series aligned to df.index:
      bar3_long_low:   the most recent long-side Bar3 anchor up to each bar
                       (forward-filled, NO cumulative ratchet; each new 0号K线 REPLACES)
      bar3_short_high: the most recent short-side Bar3 anchor up to each bar
                       (forward-filled, NO cumulative ratchet; each new 0号K线 REPLACES)

    Note: No cumulative ratchet here. The cumulative max/min logic happens in the
    backtest trailing loop, where we ALSO check that the anchor is on the correct
    side of the current price (a Bar3 anchor above current close = trend reversed =
    invalid support, must NOT be used as a stop).
    """
    n = len(df)
    highs = df["high"].values
    lows = df["low"].values

    # Consecutive higher-highs / lower-lows streak counters
    hh_streak = np.zeros(n, dtype=int)
    ll_streak = np.zeros(n, dtype=int)
    for i in range(1, n):
        if highs[i] > highs[i - 1]:
            hh_streak[i] = hh_streak[i - 1] + 1
        else:
            hh_streak[i] = 0
        if lows[i] < lows[i - 1]:
            ll_streak[i] = ll_streak[i - 1] + 1
        else:
            ll_streak[i] = 0

    bar3_long_low = np.full(n, np.nan)
    bar3_short_high = np.full(n, np.nan)

    cur_long_anchor = np.nan
    cur_short_anchor = np.nan

    for i in range(n):
        b3_idx = i - offset
        if b3_idx >= 0:
            # Uptrend 0号K线: replace long anchor with new Bar3 low
            if hh_streak[i - 1] >= trend_lookback and highs[i] <= highs[i - 1]:
                cand = lows[b3_idx]
                if not np.isnan(cand):
                    cur_long_anchor = cand
            # Downtrend 0号K线: replace short anchor with new Bar3 high
            if ll_streak[i - 1] >= trend_lookback and lows[i] >= lows[i - 1]:
                cand = highs[b3_idx]
                if not np.isnan(cand):
                    cur_short_anchor = cand
        bar3_long_low[i] = cur_long_anchor
        bar3_short_high[i] = cur_short_anchor

    return (
        pd.Series(bar3_long_low, index=df.index),
        pd.Series(bar3_short_high, index=df.index),
    )


def run_backtest(df: pd.DataFrame, rcfg: RiskConfig, bcfg: BacktestConfig) -> dict:
    """Run a single-asset backtest.

    df must contain at least: open_time, open, high, low, close, atr, and the
    signal column specified by bcfg.signal_column.
    Returns dict with trades list, equity curve, and summary stats.
    """
    if bcfg.signal_column not in df.columns:
        raise ValueError(f"signal column {bcfg.signal_column} not in df")

    n = len(df)
    if n == 0:
        return _empty_result()

    # Pre-compute kinetic bottom line for trailing stop
    kbl_low, kbl_high = _kinetic_bottom_line(df)
    # Pre-compute Bar3 anchors (theory-correct 动能底线)
    bar3_long_low, bar3_short_high = _bar3_anchors(
        df, trend_lookback=bcfg.bar3_trend_lookback, offset=bcfg.bar3_offset
    )

    opens = df["open"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    atrs = df["atr"].values.astype(float)
    signals = df[bcfg.signal_column].values.astype(int)
    kbl_low_vals = kbl_low.values.astype(float)
    kbl_high_vals = kbl_high.values.astype(float)
    bar3_long_vals = bar3_long_low.values.astype(float)
    bar3_short_vals = bar3_short_high.values.astype(float)

    # State
    equity = 1.0
    position = None  # dict: side, entry_price, entry_idx, stop, tp, peak_kbl
    pending_signal = 0  # signal scheduled at bar i close, executes at bar i+1 open
    trades = []
    equity_curve = np.empty(n)
    equity_curve[:] = np.nan

    for i in range(n):
        # 1. If we have a pending signal from bar i-1 close, execute at bar i open
        if pending_signal != 0 and position is None:
            side = pending_signal
            entry_raw = opens[i]
            atr_val = atrs[i] if not np.isnan(atrs[i]) else 0.0
            if atr_val <= 0:
                pending_signal = 0
            else:
                entry_price = apply_cost(entry_raw, side, rcfg, is_entry=True)
                stop = compute_stop(entry_raw, side, atr_val, rcfg)
                if bcfg.exit_mode == "atr_spec":
                    tp = compute_take_profit(entry_raw, side, atr_val, rcfg)
                else:
                    # All trailing modes: no fixed TP (use ±inf to never hit)
                    if side == 1:
                        tp = np.inf
                    else:
                        tp = -np.inf
                # Initial trailing anchor depends on exit_mode:
                # - kinetic_trail/adaptive/asymmetry: EMA(8) low/high (legacy proxy)
                # - kinetic_bar3: Bar3 anchor (theory-correct 动能底线)
                # - kinetic_atr: peak/trough from entry price
                if bcfg.exit_mode == "kinetic_bar3":
                    if side == 1:
                        bar3_val = bar3_long_vals[i]
                        # Use Bar3 anchor as initial stop ONLY if it's below entry (valid support)
                        # AND tighter than ATR stop (i.e., bar3_val > atr_stop, both below entry)
                        if (not np.isnan(bar3_val)) and bar3_val < entry_raw and bar3_val > stop:
                            stop = float(bar3_val)
                        trail_anchor = stop  # trail anchor starts at the initial stop
                    else:
                        bar3_val = bar3_short_vals[i]
                        # Use Bar3 anchor as initial stop ONLY if it's above entry (valid resistance)
                        # AND tighter than ATR stop (i.e., bar3_val < atr_stop, both above entry)
                        if (not np.isnan(bar3_val)) and bar3_val > entry_raw and bar3_val < stop:
                            stop = float(bar3_val)
                        trail_anchor = stop
                else:
                    if side == 1:
                        trail_anchor = kbl_low_vals[i] if not np.isnan(kbl_low_vals[i]) else stop
                    else:
                        trail_anchor = kbl_high_vals[i] if not np.isnan(kbl_high_vals[i]) else stop
                position = {
                    "side": side,
                    "entry_price": entry_price,
                    "entry_raw": entry_raw,
                    "entry_idx": i,
                    "stop": stop,
                    "tp": tp,
                    "trail_anchor": trail_anchor,
                    "peak_pnl_pct": 0.0,
                }
                pending_signal = 0

        # 2. If in position, check exits on this bar's high/low
        if position is not None:
            side = position["side"]
            entry_price = position["entry_price"]
            hi = highs[i]
            lo = lows[i]
            # Update trailing anchor for kinetic_trail / kinetic_atr / adaptive / asymmetry / kinetic_bar3
            if bcfg.exit_mode in ("kinetic_trail", "adaptive", "asymmetry"):
                if side == 1:
                    new_anchor = kbl_low_vals[i] if not np.isnan(kbl_low_vals[i]) else position["trail_anchor"]
                    # Trailing stop ratchets up only
                    if new_anchor > position["trail_anchor"]:
                        position["trail_anchor"] = new_anchor
                    # Use max(initial_stop, trail_anchor) as effective stop
                    eff_stop = max(position["stop"], position["trail_anchor"])
                    position["stop"] = eff_stop
                else:
                    new_anchor = kbl_high_vals[i] if not np.isnan(kbl_high_vals[i]) else position["trail_anchor"]
                    if new_anchor < position["trail_anchor"] or position["trail_anchor"] == 0:
                        position["trail_anchor"] = new_anchor
                    eff_stop = min(position["stop"], position["trail_anchor"])
                    position["stop"] = eff_stop
            elif bcfg.exit_mode == "kinetic_bar3":
                # Theory-correct 动能底线: trail follows Bar3 anchor.
                # Only update anchor if it's on the correct side of current price
                # (a Bar3 anchor above current low for long = trend reversed = invalid).
                # Stop ratchets UP only (long) / DOWN only (short) - never widens.
                if side == 1:
                    cand = bar3_long_vals[i]
                    # Valid only if anchor is below current low (still a support)
                    if (not np.isnan(cand)) and cand < lo and cand > position["trail_anchor"]:
                        position["trail_anchor"] = cand
                    eff_stop = max(position["stop"], position["trail_anchor"])
                    position["stop"] = eff_stop
                else:
                    cand = bar3_short_vals[i]
                    # Valid only if anchor is above current high (still a resistance)
                    if (not np.isnan(cand)) and cand > hi and (np.isnan(position["trail_anchor"]) or cand < position["trail_anchor"]):
                        position["trail_anchor"] = cand
                    eff_stop = min(position["stop"], position["trail_anchor"])
                    position["stop"] = eff_stop
            elif bcfg.exit_mode == "kinetic_atr":
                # ATR trailing stop (chandelier-like): entry -/+ n*ATR from peak/trough
                if side == 1:
                    peak = max(position.get("peak", entry_price), hi)
                    position["peak"] = peak
                    new_stop = peak - rcfg.stop_atr_mult * (atrs[i] if not np.isnan(atrs[i]) else 0)
                    if new_stop > position["stop"]:
                        position["stop"] = new_stop
                else:
                    trough = min(position.get("trough", entry_price), lo)
                    position["trough"] = trough
                    new_stop = trough + rcfg.stop_atr_mult * (atrs[i] if not np.isnan(atrs[i]) else 0)
                    if new_stop < position["stop"] or position["stop"] == 0:
                        position["stop"] = new_stop

            # Check stop hit
            stop = position["stop"]
            tp = position["tp"]
            exit_price_raw = None
            exit_reason = None
            if side == 1:
                # Stop is below; if low <= stop, exit at stop
                if lo <= stop:
                    exit_price_raw = stop
                    exit_reason = "stop"
                elif tp != np.inf and hi >= tp:
                    exit_price_raw = tp
                    exit_reason = "tp"
            else:
                # Short: stop is above; if high >= stop, exit at stop
                if hi >= stop:
                    exit_price_raw = stop
                    exit_reason = "stop"
                elif tp != -np.inf and lo <= tp:
                    exit_price_raw = tp
                    exit_reason = "tp"

            if exit_price_raw is not None:
                exit_price = apply_cost(exit_price_raw, side, rcfg, is_entry=False)
                if side == 1:
                    ret_pct = (exit_price - entry_price) / entry_price
                else:
                    ret_pct = (entry_price - exit_price) / entry_price
                trades.append({
                    "entry_idx": position["entry_idx"],
                    "exit_idx": i,
                    "side": side,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "ret_pct": ret_pct,
                    "reason": exit_reason,
                })
                equity *= (1.0 + ret_pct * bcfg.position_size_pct)
                position = None

        # 3. If no position, check signal at this bar's close -> schedule pending
        if position is None and i + 1 < n:
            sig = signals[i]
            if sig == 1 and bcfg.allow_long:
                pending_signal = 1
            elif sig == -1 and bcfg.allow_short:
                pending_signal = -1
            else:
                pending_signal = 0

        equity_curve[i] = equity

    # If still in position at end, mark-to-market close at last close
    if position is not None:
        side = position["side"]
        entry_price = position["entry_price"]
        last_close = closes[-1]
        exit_price = apply_cost(last_close, side, rcfg, is_entry=False)
        if side == 1:
            ret_pct = (exit_price - entry_price) / entry_price
        else:
            ret_pct = (entry_price - exit_price) / entry_price
        trades.append({
            "entry_idx": position["entry_idx"],
            "exit_idx": n - 1,
            "side": side,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "ret_pct": ret_pct,
            "reason": "eod",
        })
        equity *= (1.0 + ret_pct * bcfg.position_size_pct)
        equity_curve[-1] = equity

    # Forward-fill equity curve
    eq_series = pd.Series(equity_curve, index=df.index)
    eq_series = eq_series.ffill().fillna(1.0)
    return _summarize(trades, eq_series)


def _summarize(trades: list, equity: pd.Series) -> dict:
    if len(trades) == 0:
        return {
            "n_trades": 0,
            "net_return_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate": 0.0,
            "equity_curve": equity,
            "trades": trades,
        }
    eq = equity.dropna()
    rets = eq.pct_change().fillna(0.0)
    # Sharpe annualized assuming 4h bars (6 bars/day, 365 days -> 2190 bars/year)
    bars_per_year = 6 * 365
    if rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(bars_per_year))
    else:
        sharpe = 0.0
    peak = eq.cummax()
    dd = (eq - peak) / peak
    max_dd = float(dd.min() * 100)
    net = float((eq.iloc[-1] / eq.iloc[0] - 1) * 100)
    wins = [t for t in trades if t["ret_pct"] > 0]
    win_rate = float(len(wins) / len(trades)) if trades else 0.0
    return {
        "n_trades": len(trades),
        "net_return_pct": net,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd,
        "win_rate": win_rate,
        "equity_curve": equity,
        "trades": trades,
    }


def _empty_result() -> dict:
    return {
        "n_trades": 0,
        "net_return_pct": 0.0,
        "sharpe": 0.0,
        "max_drawdown_pct": 0.0,
        "win_rate": 0.0,
        "equity_curve": pd.Series([1.0]),
        "trades": [],
    }
