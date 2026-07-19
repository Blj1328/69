"""KMT backtest engine with pending-signal mechanism and exit modes.

Look-ahead protection:
  - signal at bar i close -> pending order -> filled at bar i+1 open
  - higher-TF concordance uses close_time searchsorted (already in signals.py)

Exit modes:
  - atr_spec      : fixed 1.5*ATR stop, 3*ATR take-profit
  - kinetic_trail : kinetic-baseline trailing stop (no fixed TP), short TP=-inf
  - kinetic_atr   : max(kinetic_trail, atr_spec stop)
  - adaptive      : kinetic_trail with ATR-band tightening when ADX>25
  - asymmetry     : long=kinetic_trail, short=atr_spec
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .indicators import KineticConfig
from .risk import RiskConfig, apply_cost, compute_stop, compute_take_profit


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"   # atr_spec | kinetic_trail | kinetic_atr | adaptive | asymmetry
    signal_mode: str = "lenient"        # strict | lenient
    initial_capital: float = 100_000.0
    position_size_pct: float = 1.0      # fraction of equity per trade (no leverage)
    max_hold_bars: int = 200


def _kinetic_baseline(df: pd.DataFrame) -> pd.Series:
    """Kinetic baseline = EMA52 minus dynamic offset driven by DIF sign.

    When DIF > 0 (bull) baseline lags below EMA52 (supports longs);
    when DIF < 0 baseline leads above EMA52 (supports shorts).
    Offset = |DIF| (raw, scaled by ATR smoothing to keep volatility aware).
    """
    ema52 = df["ema52"]
    dif = df["dif"]
    atr = df["atr"].fillna(0.0)
    offset = (dif.abs() * 0.5 + atr * 0.2)
    baseline = ema52 - np.sign(dif) * offset
    return baseline


def backtest(df: pd.DataFrame, kcfg: KineticConfig, rcfg: RiskConfig, bcfg: BacktestConfig) -> Dict:
    """Run a single-asset backtest. df must already be enriched with indicators+signals.

    Returns dict with trades list, equity curve, metrics.
    """
    if df.empty or len(df) < 100:
        return _empty_result()

    side_col = "side" if bcfg.signal_mode == "strict" else "side_lenient"
    signal_col = "signal" if bcfg.signal_mode == "strict" else "signal_lenient"
    if side_col not in df.columns:
        return _empty_result()

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].fillna(0.0).values
    ema52 = df["ema52"].values
    adx = df["adx"].fillna(0.0).values
    sides = df[side_col].values
    turn_dirs = df["turn_dir"].fillna(0).values if "turn_dir" in df.columns else np.zeros(len(df))
    indices = df.index

    baseline = _kinetic_baseline(df).values

    equity = bcfg.initial_capital
    equity_curve = np.full(len(df), equity)
    trades: List[Dict] = []
    position = None  # dict: entry_idx, side, entry_price, stop, tp, baseline_at_entry, bars_held

    for i in range(len(df)):
        # ---- manage open position: check stops/TP/trail at bar i (using bar i high/low) ----
        if position is not None:
            pos = position
            pos["bars_held"] += 1
            hit_stop = False
            hit_tp = False
            exit_price = None
            exit_reason = None

            if pos["side"] == 1:
                # long: stop below, TP above
                if not np.isinf(pos["stop"]) and lows[i] <= pos["stop"]:
                    exit_price = pos["stop"]
                    hit_stop = True
                elif not np.isinf(pos["tp"]) and pos["tp"] > 0 and highs[i] >= pos["tp"]:
                    exit_price = pos["tp"]
                    hit_tp = True
            else:
                # short: stop above, TP below
                if not np.isinf(pos["stop"]) and highs[i] >= pos["stop"]:
                    exit_price = pos["stop"]
                    hit_stop = True
                elif not np.isinf(pos["tp"]) and pos["tp"] > 0 and lows[i] <= pos["tp"]:
                    exit_price = pos["tp"]
                    hit_tp = True

            # update trailing baseline (only tighter direction)
            if not hit_stop and not hit_tp:
                if bcfg.exit_mode == "kinetic_0bar":
                    # 0号K线/3号K线 horizontal trail:
                    # when a new 0号K线 triggers (turn_dir != 0), update stop to
                    # the extreme of the last 4 bars (0,1,2,3) — only tighter direction.
                    if turn_dirs[i] != 0 and i >= 3:
                        if pos["side"] == 1:
                            new_stop = float(np.min(lows[i - 3: i + 1]))
                            if new_stop > pos["stop"]:
                                pos["stop"] = new_stop
                        else:
                            new_stop = float(np.max(highs[i - 3: i + 1]))
                            if new_stop < pos["stop"]:
                                pos["stop"] = new_stop
                else:
                    new_base = baseline[i]
                    if pos["side"] == 1:
                        # long trail: only raise the stop
                        cand = max(pos["stop"], new_base) if not np.isnan(new_base) else pos["stop"]
                        if bcfg.exit_mode == "kinetic_atr":
                            atr_stop = closes[i] - rcfg.stop_atr_mult * atrs[i]
                            cand = max(cand, atr_stop)
                        elif bcfg.exit_mode == "adaptive":
                            tighten = 1.0 if adx[i] <= 25 else 0.6
                            atr_stop = closes[i] - rcfg.stop_atr_mult * atrs[i] * tighten
                            cand = max(cand, atr_stop)
                        pos["stop"] = cand if cand != -np.inf else pos["stop"]
                    else:
                        # short trail: only lower the stop
                        cand = min(pos["stop"], new_base) if not np.isnan(new_base) else pos["stop"]
                        if bcfg.exit_mode == "kinetic_atr":
                            atr_stop = closes[i] + rcfg.stop_atr_mult * atrs[i]
                            cand = min(cand, atr_stop)
                        elif bcfg.exit_mode == "adaptive":
                            tighten = 1.0 if adx[i] <= 25 else 0.6
                            atr_stop = closes[i] + rcfg.stop_atr_mult * atrs[i] * tighten
                            cand = min(cand, atr_stop)
                        pos["stop"] = cand if cand != np.inf else pos["stop"]

            # max-hold forced exit
            if not hit_stop and not hit_tp and pos["bars_held"] >= bcfg.max_hold_bars:
                exit_price = closes[i]
                exit_reason = "max_hold"

            if hit_stop:
                exit_reason = "stop"
            elif hit_tp:
                exit_reason = "tp"

            if exit_price is not None:
                # apply cost on exit (sell for long, buy for short)
                exit_filled = apply_cost(exit_price, pos["side"], rcfg, is_entry=False)
                entry_filled = pos["entry_filled"]
                if pos["side"] == 1:
                    pnl = (exit_filled - entry_filled) * pos["qty"]
                else:
                    pnl = (entry_filled - exit_filled) * pos["qty"]
                equity += pnl
                trades.append({
                    "entry_idx": pos["entry_idx"], "exit_idx": i,
                    "entry_time": indices[pos["entry_idx"]], "exit_time": indices[i],
                    "side": pos["side"], "entry_price": entry_filled, "exit_price": exit_filled,
                    "qty": pos["qty"], "pnl": pnl, "ret_pct": pnl / (entry_filled * pos["qty"]) * 100 if entry_filled * pos["qty"] > 0 else 0.0,
                    "reason": exit_reason, "bars_held": pos["bars_held"],
                })
                position = None

        # ---- pending signal from bar i-1 -> fill at bar i open ----
        if position is None and i > 0:
            sig_side = sides[i - 1]
            if sig_side != 0 and not np.isnan(atrs[i - 1]) and atrs[i - 1] > 0:
                entry_price = opens[i]
                atr_val = atrs[i - 1]  # use the signal bar's ATR
                if entry_price <= 0 or np.isnan(entry_price):
                    pass
                else:
                    # position size
                    notional = equity * bcfg.position_size_pct
                    qty = notional / entry_price
                    if qty <= 0:
                        pass
                    else:
                        stop = compute_stop(entry_price, sig_side, atr_val, rcfg)
                        if bcfg.exit_mode == "atr_spec":
                            tp = compute_take_profit(entry_price, sig_side, atr_val, rcfg)
                        elif bcfg.exit_mode == "asymmetry":
                            tp = compute_take_profit(entry_price, sig_side, atr_val, rcfg) if sig_side == -1 else -np.inf
                        else:
                            # kinetic_trail / kinetic_atr / adaptive -> no fixed TP
                            tp = -np.inf if sig_side == 1 else np.inf
                            # NOTE: shorts should also have no fixed TP -> use -inf for both sides
                            # so the TP condition never triggers. (Set tp = -inf for both sides.)
                            tp = -np.inf
                        # entry baseline for trail init
                        base_init = baseline[i - 1]
                        if bcfg.exit_mode == "kinetic_0bar":
                            # 0号K线 = signal bar (i-1); 3号K线极值 = extreme of bars [i-4 .. i-1]
                            sig_j = i - 1
                            if sig_side == 1:
                                if sig_j >= 3:
                                    init_stop = float(np.min(lows[sig_j - 3: sig_j + 1]))
                                else:
                                    init_stop = stop if not np.isnan(stop) else entry_price * 0.95
                            else:
                                if sig_j >= 3:
                                    init_stop = float(np.max(highs[sig_j - 3: sig_j + 1]))
                                else:
                                    init_stop = stop if not np.isnan(stop) else entry_price * 1.05
                        elif sig_side == 1:
                            init_stop = stop if not np.isnan(stop) else entry_price * 0.95
                            if bcfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive"):
                                init_stop = max(init_stop, base_init) if not np.isnan(base_init) else init_stop
                        else:
                            init_stop = stop if not np.isnan(stop) else entry_price * 1.05
                            if bcfg.exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive"):
                                init_stop = min(init_stop, base_init) if not np.isnan(base_init) else init_stop
                        entry_filled = apply_cost(entry_price, sig_side, rcfg, is_entry=True)
                        position = {
                            "entry_idx": i, "side": sig_side,
                            "entry_price": entry_price, "entry_filled": entry_filled,
                            "qty": qty, "stop": init_stop, "tp": tp,
                            "bars_held": 0,
                        }

        equity_curve[i] = equity

    return _finalize(df, trades, equity_curve, bcfg.initial_capital)


def _empty_result() -> Dict:
    return {"trades": [], "equity_curve": np.array([]),
            "net_return_pct": 0.0, "sharpe": 0.0, "n_trades": 0,
            "win_rate": 0.0, "max_dd_pct": 0.0}


def _finalize(df: pd.DataFrame, trades: List[Dict], equity_curve: np.ndarray, init_cap: float) -> Dict:
    if len(equity_curve) == 0:
        return _empty_result()
    net = (equity_curve[-1] / init_cap - 1) * 100
    # per-bar returns for sharpe
    eq = pd.Series(equity_curve)
    rets = eq.pct_change().fillna(0.0)
    if rets.std() > 0:
        # annualise: 4h -> 6 bars/day -> 365*6=2190 bars/yr
        sharpe = float(rets.mean() / rets.std() * np.sqrt(2190))
    else:
        sharpe = 0.0
    n = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    win_rate = wins / n * 100 if n > 0 else 0.0
    # max drawdown
    peak = np.maximum.accumulate(equity_curve)
    dd = (equity_curve - peak) / np.where(peak > 0, peak, 1.0)
    max_dd = float(-dd.min() * 100)
    return {
        "trades": trades, "equity_curve": equity_curve,
        "net_return_pct": float(net), "sharpe": float(sharpe),
        "n_trades": n, "win_rate": float(win_rate), "max_dd_pct": max_dd,
    }
