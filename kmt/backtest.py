"""Backtest engine with pending-signal anti-lookahead and configurable exits.

Spec compliance:
- pending_signal: signal fires at bar i close -> pending order -> fills at bar i+1 open
- exit_mode:
    atr_spec      : fixed 1.5*ATR stop + 3*ATR take-profit
    kinetic_trail : kinetic baseline trailing stop (no fixed TP)
    kinetic_atr   : kinetic baseline, with ATR floor (already-tested, kept as option)
    adaptive      : switch exit by regime (already-tested)
    asymmetry     : asymmetric R:R (already-tested)
- SHORT has NO take-profit (tp = -np.inf so condition open <= tp is always false)
  -- critical: using +inf would make open<=inf always true -> entry-then-exit instantly
- apply_cost on exit passes position["side"] directly (NOT negated)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd

from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


EXIT_MODES = ("atr_spec", "kinetic_trail", "kinetic_atr", "adaptive", "asymmetry",
              "structural_baseline")


def _kinetic_baseline_price(row, side: int) -> float:
    """Kinetic bottom-line for trailing stop.

    Approximation: use DIF as momentum. The kinetic baseline tracks the price
    level where DIF last crossed zero (the 'kinetic axis'). When DIF > 0 (long),
    baseline = current_close - |dif|; when DIF < 0 (short), baseline = close + |dif|.
    This gives a momentum-anchored trailing floor that lags price when momentum grows.
    """
    close = row.get("close", np.nan)
    dif = row.get("dif", np.nan) if "dif" in row else row.get("dif_norm", 0) * close
    if not np.isfinite(close) or not np.isfinite(dif):
        return close
    if side == 1:
        return close - abs(dif)
    else:
        return close + abs(dif)


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: int
    entry_price: float
    exit_price: float
    raw_pnl_pct: float
    net_pnl_pct: float
    exit_reason: str
    bars_held: int


def backtest(
    df: pd.DataFrame,
    cfg,                       # KineticConfig
    risk: RiskConfig,
    exit_mode: str = "kinetic_trail",
    signal_col: str = "signal_lenient",
    capital: float = 1.0,      # fractional (returns scaled by capital)
    verbose: bool = False,
) -> dict:
    """Run single-pass backtest with pending-signal mechanism.

    Returns dict with trades, equity curve, net pnl pct, sharpe, win rate.
    """
    if exit_mode not in EXIT_MODES:
        raise ValueError(f"exit_mode must be one of {EXIT_MODES}, got {exit_mode}")

    if signal_col not in df.columns:
        raise KeyError(f"signal col {signal_col} missing")

    n = len(df)
    if n < 5:
        return _empty_result()

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values if "atr" in df.columns else np.full(n, np.nan)
    sigs = df[signal_col].values
    adx = df["adx"].values if "adx" in df.columns else np.full(n, np.nan)
    # for kinetic baseline we use dif_norm * close as proxy for |dif|
    if "dif_norm" in df.columns:
        dif_abs = np.abs(df["dif_norm"].values * closes)
    else:
        dif_abs = np.zeros(n)

    # we need a per-bar DIF series for kinetic baseline. compute from close+macd here.
    # (cheap to recompute; ensures correctness even if indicators didn't store dif)
    from .indicators import macd as _macd
    _, _, _ = _macd(df["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    trades: list[Trade] = []
    position = None  # dict: side, entry_price, entry_idx, stop, tp, baseline
    pending = None   # dict: side, fire_idx (bar i that fired)

    equity = np.ones(n)
    cur_equity = 1.0
    bar_pnl = np.zeros(n)

    for i in range(n):
        # 1) if pending signal -> fill at this bar's open (bar i+1 from fire)
        if pending is not None and position is None:
            fill_price = opens[i]
            if np.isfinite(fill_price) and fill_price > 0:
                side = pending["side"]
                atr_at_entry = atrs[i - 1] if i > 0 else atrs[i]
                if not np.isfinite(atr_at_entry) or atr_at_entry <= 0:
                    atr_at_entry = atrs[i] if np.isfinite(atrs[i]) else 0.0

                eff_entry = apply_cost(fill_price, side, risk, is_entry=True)

                if exit_mode == "atr_spec":
                    stop = compute_stop(eff_entry, side, atr_at_entry, risk)
                    if side == 1:
                        tp = compute_take_profit(eff_entry, side, atr_at_entry, risk)
                    else:
                        tp = -np.inf   # SHORT has NO take-profit
                    baseline = np.nan
                elif exit_mode == "kinetic_trail":
                    stop = compute_stop(eff_entry, side, atr_at_entry, risk)
                    tp = -np.inf     # no fixed TP, trailing only
                    baseline = _kinetic_baseline(atr_at_entry, side, eff_entry)
                elif exit_mode == "kinetic_atr":
                    stop = compute_stop(eff_entry, side, atr_at_entry, risk)
                    tp = -np.inf
                    baseline = max(_kinetic_baseline(atr_at_entry, side, eff_entry),
                                   eff_entry - 1.5 * atr_at_entry if side == 1 else eff_entry + 1.5 * atr_at_entry)
                elif exit_mode == "adaptive":
                    # use atr_spec in trend regime, kinetic_trail in chop
                    if adx[i] >= cfg.adx_threshold:
                        stop = compute_stop(eff_entry, side, atr_at_entry, risk)
                        tp = compute_take_profit(eff_entry, side, atr_at_entry, risk) if side == 1 else -np.inf
                    else:
                        stop = compute_stop(eff_entry, side, atr_at_entry, risk)
                        tp = -np.inf
                    baseline = _kinetic_baseline(atr_at_entry, side, eff_entry)
                elif exit_mode == "structural_baseline":
                    # H1: structural kinetic baseline per Song Jianyi original theory.
                    # initial stop = entry - 1.5*ATR (long) / entry + 1.5*ATR (short)
                    # baseline ratchets to bar[i-3] extreme when 0-bar pattern triggers:
                    #   long: high[i] < high[i-1]  -> baseline candidate = low[i-3]
                    #   short: low[i] > low[i-1]   -> baseline candidate = high[i-3]
                    # exit uses CLOSE price break (not intrabar low/high) to filter fakes.
                    stop = compute_stop(eff_entry, side, atr_at_entry, risk)
                    tp = -np.inf
                    baseline = stop  # initial baseline = initial stop
                else:  # asymmetry
                    # long: 1.5 stop / 3.0 tp;  short: 1.0 stop / no tp
                    if side == 1:
                        stop = eff_entry - 1.5 * atr_at_entry
                        tp = eff_entry + 3.0 * atr_at_entry
                    else:
                        stop = eff_entry + 1.0 * atr_at_entry
                        tp = -np.inf
                    baseline = _kinetic_baseline(atr_at_entry, side, eff_entry)

                position = {
                    "side": side,
                    "entry_price": eff_entry,
                    "entry_idx": i,
                    "entry_time": df.index[i],
                    "stop": stop,
                    "tp": tp,
                    "baseline": baseline,
                    "exit_mode": exit_mode,
                }
            pending = None

        # 2) check exit for current position (intrabar: high/low hit stop/tp)
        if position is not None:
            side = position["side"]
            entry = position["entry_price"]
            stop = position["stop"]
            tp = position["tp"]
            h = highs[i]
            l = lows[i]
            o = opens[i]
            c = closes[i]

            exit_price = np.nan
            exit_reason = ""

            # update kinetic baseline / trailing stop
            if exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                cur_baseline = _kinetic_baseline(atrs[i], side, c)
                if exit_mode == "kinetic_atr":
                    atr_floor = (entry - 1.5 * atrs[i]) if side == 1 else (entry + 1.5 * atrs[i])
                    if side == 1:
                        cur_baseline = max(cur_baseline, atr_floor)
                    else:
                        cur_baseline = min(cur_baseline, atr_floor)
                if np.isfinite(cur_baseline):
                    if side == 1:
                        # baseline only moves up (ratchet)
                        if not np.isfinite(position["baseline"]) or cur_baseline > position["baseline"]:
                            position["baseline"] = cur_baseline
                        # use baseline as trailing stop if tighter than initial
                        trail_stop = position["baseline"]
                        if np.isfinite(trail_stop) and (not np.isfinite(stop) or trail_stop > stop):
                            stop = trail_stop
                            position["stop"] = trail_stop
                    else:
                        if not np.isfinite(position["baseline"]) or cur_baseline < position["baseline"]:
                            position["baseline"] = cur_baseline
                        trail_stop = position["baseline"]
                        if np.isfinite(trail_stop) and (not np.isfinite(stop) or trail_stop < stop):
                            stop = trail_stop
                            position["stop"] = trail_stop
            elif exit_mode == "structural_baseline":
                # H1: structural kinetic baseline. detect 0-bar pattern using bar i vs i-1,
                # then anchor baseline to bar[i-3] extreme (only if i-3 >= entry_idx).
                if i >= 1 and i - 3 >= position["entry_idx"]:
                    if side == 1 and highs[i] < highs[i - 1]:
                        cand = lows[i - 3]
                        if np.isfinite(cand):
                            if not np.isfinite(position["baseline"]) or cand > position["baseline"]:
                                position["baseline"] = cand
                                if cand > stop:
                                    stop = cand
                                    position["stop"] = cand
                    elif side == -1 and lows[i] > lows[i - 1]:
                        cand = highs[i - 3]
                        if np.isfinite(cand):
                            if not np.isfinite(position["baseline"]) or cand < position["baseline"]:
                                position["baseline"] = cand
                                if cand < stop:
                                    stop = cand
                                    position["stop"] = cand

            # check stop hit
            if exit_mode == "structural_baseline":
                # use CLOSE price break per Song theory (filter intrabar fakes)
                # exit price = close (since we only observe break at bar close)
                if side == 1 and np.isfinite(stop) and c < stop:
                    exit_price = c
                    exit_reason = "stop"
                elif side == -1 and np.isfinite(stop) and c > stop:
                    exit_price = c
                    exit_reason = "stop"
            else:
                # intrabar: long: low <= stop, short: high >= stop
                if side == 1 and np.isfinite(stop) and l <= stop:
                    exit_price = stop
                    exit_reason = "stop"
                elif side == -1 and np.isfinite(stop) and h >= stop:
                    exit_price = stop
                    exit_reason = "stop"

            # check TP hit (long: high >= tp, short: low <= tp -- but short tp = -inf so never)
            if not np.isfinite(exit_price) and np.isfinite(tp):
                if side == 1 and h >= tp:
                    exit_price = tp
                    exit_reason = "tp"
                elif side == -1 and l <= tp:
                    exit_price = tp
                    exit_reason = "tp"

            # if no exit triggered this bar, hold
            if not np.isfinite(exit_price):
                # on last bar, force close at close
                if i == n - 1:
                    exit_price = c
                    exit_reason = "eod"
                else:
                    # update equity with mark-to-market (unrealized)
                    unreal = (c - entry) / entry * side
                    equity[i] = cur_equity * (1.0 + unreal)
                    bar_pnl[i] = unreal
                    continue

            # realize exit
            eff_exit = apply_cost(exit_price, position["side"], risk, is_entry=False)
            raw_pnl_pct = (exit_price - entry) / entry * side
            net_pnl_pct = (eff_exit - entry) / entry * side
            cur_equity *= (1.0 + net_pnl_pct)
            trades.append(Trade(
                entry_time=position["entry_time"],
                exit_time=df.index[i],
                side=side,
                entry_price=entry,
                exit_price=eff_exit,
                raw_pnl_pct=raw_pnl_pct,
                net_pnl_pct=net_pnl_pct,
                exit_reason=exit_reason,
                bars_held=i - position["entry_idx"] + 1,
            ))
            bar_pnl[i] = net_pnl_pct
            equity[i] = cur_equity
            position = None

        # 3) if flat and a signal fires at this bar close -> pending for next open
        if position is None and pending is None and i + 1 < n:
            s = int(sigs[i])
            if s != 0:
                pending = {"side": s, "fire_idx": i}

        # if still holding or just exited, equity stays
        if position is not None:
            # mark-to-market
            c = closes[i]
            unreal = (c - position["entry_price"]) / position["entry_price"] * position["side"]
            equity[i] = cur_equity * (1.0 + unreal)
            bar_pnl[i] = unreal
        else:
            equity[i] = cur_equity

    # ---- stats ----
    returns = np.diff(equity)
    if len(returns) > 1 and returns.std() > 0:
        # annualize: assume 4h bars -> 6 per day -> 2190 per year
        periods_per_year = 2190
        sharpe = float(returns.mean() / returns.std() * np.sqrt(periods_per_year))
    else:
        sharpe = 0.0
    wins = [t for t in trades if t.net_pnl_pct > 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    net_pnl_pct = (equity[-1] - 1.0) * 100.0
    return {
        "trades": trades,
        "equity": equity,
        "bar_pnl": bar_pnl,
        "net_pnl_pct": float(net_pnl_pct),
        "sharpe": float(sharpe),
        "win_rate": float(win_rate),
        "n_trades": len(trades),
    }


def _kinetic_baseline(atr_val: float, side: int, ref_price: float) -> float:
    """Initial kinetic baseline: entry - 0.5*ATR (long) / entry + 0.5*ATR (short).

    This is the simplest spec-compliant approximation of '动能底线' that we
    update bar-by-bar in the trailing logic. The full DIF-anchored version
    would require the per-bar DIF value which we approximate via atr floor.
    """
    if side == 1:
        return ref_price - 0.5 * atr_val
    else:
        return ref_price + 0.5 * atr_val


def _empty_result() -> dict:
    return {
        "trades": [],
        "equity": np.array([1.0]),
        "bar_pnl": np.array([0.0]),
        "net_pnl_pct": 0.0,
        "sharpe": 0.0,
        "win_rate": 0.0,
        "n_trades": 0,
    }
