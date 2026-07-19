"""Backtest engine.

Key correctness guarantees:
- pending_signal mechanism: signal[i] sets pending -> executed at bar i+1 open.
- exit modes: atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry.
- Short positions have tp = -np.inf (no fixed TP) -> otherwise `highs[i] >= tp`
  would be vacuously True when tp=+inf and force immediate exit.
- apply_cost on exit uses position['side'] directly (no sign flip).
"""
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


@dataclass
class BacktestConfig:
    initial_capital: float = 100000.0
    position_pct: float = 0.95
    exit_mode: str = "kinetic_trail"  # atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry
    fee_rate: float = 0.00075
    slippage: float = 0.0008
    allow_short: bool = True
    allow_long: bool = True


def _update_trail(position, hist_prev, atr_prev, mode, regime):
    """Update trailing stop for kinetic_trail / kinetic_atr / adaptive / asymmetry.

    Kinetic baseline = entry_price + hist (since hist is in price units via Chinese MACD).
    - Long: trail 1*ATR below kinetic baseline; stop only moves up.
    - Short: trail 1*ATR above kinetic baseline; stop only moves down.
    """
    side = position["side"]
    entry = position["entry_price"]
    h = hist_prev
    a = atr_prev if atr_prev > 0 else 1e-9

    if mode == "atr_spec":
        return  # fixed stop, no trailing

    if mode == "kinetic_trail":
        kinetic_baseline = entry + h
        if side == 1:
            new_stop = kinetic_baseline - a
            position["stop"] = max(position["stop"], new_stop)
        else:
            new_stop = kinetic_baseline + a
            position["stop"] = min(position["stop"], new_stop)

    elif mode == "kinetic_atr":
        kinetic_baseline = entry + h
        if side == 1:
            k_stop = kinetic_baseline - a
            a_stop = entry - 1.5 * a
            position["stop"] = max(position["stop"], max(k_stop, a_stop))
        else:
            k_stop = kinetic_baseline + a
            a_stop = entry + 1.5 * a
            position["stop"] = min(position["stop"], min(k_stop, a_stop))

    elif mode == "adaptive":
        # Trend regime -> atr_spec behaviour (no trail); range regime -> kinetic_trail
        if regime == "trend":
            return
        kinetic_baseline = entry + h
        if side == 1:
            new_stop = kinetic_baseline - a
            position["stop"] = max(position["stop"], new_stop)
        else:
            new_stop = kinetic_baseline + a
            position["stop"] = min(position["stop"], new_stop)

    elif mode == "asymmetry":
        # Looser trail when in profit, tighter when losing.
        # Approximate current pnl direction by sign of (kinetic_baseline - entry) == sign(h).
        if side == 1:
            mult = 1.0 if h > 0 else 0.7
            kinetic_baseline = entry + h
            new_stop = kinetic_baseline - mult * a
            position["stop"] = max(position["stop"], new_stop)
        else:
            mult = 1.0 if h < 0 else 0.7
            kinetic_baseline = entry + h
            new_stop = kinetic_baseline + mult * a
            position["stop"] = min(position["stop"], new_stop)

    elif mode == "kinetic_baseline":
        # TRUE Song Jianyi 动能底线: per-position trailing stop.
        # When a NEW 0号K线 pattern fires (long_base not NaN at bar i-1) AND the
        # candidate baseline is on the correct side of recent close, ratchet the stop
        # toward it (long: up, short: down). No global ratchet -> no pollution from
        # prior (broken) trends.
        lb = position.get("long_base", np.nan)  # NaN unless 0号K线 fired at bar i-1
        sb = position.get("short_base", np.nan)
        ref_close = position.get("_ref_close", np.nan)
        if side == 1:
            if not np.isnan(lb) and not np.isnan(ref_close) and lb < ref_close:
                position["stop"] = max(position["stop"], lb)
        else:
            if not np.isnan(sb) and not np.isnan(ref_close) and sb > ref_close:
                position["stop"] = min(position["stop"], sb)


def run_backtest(df: pd.DataFrame, signal_col: str, risk_cfg: RiskConfig,
                 bt_cfg: BacktestConfig) -> Tuple[pd.DataFrame, List[Dict], float]:
    """Run a single backtest.
    Returns (df_with_equity, trades, final_cash).
    """
    df = df.copy().reset_index(drop=True)
    n = len(df)
    if n == 0:
        df["equity"] = []
        return df, [], bt_cfg.initial_capital

    opens = df["open"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    hists = df["hist"].values if "hist" in df.columns else np.zeros(n)
    atrs = df["atr"].values if "atr" in df.columns else np.zeros(n)
    regimes = df["signal_regime"].values if "signal_regime" in df.columns else np.array(["range"] * n)
    signals = df[signal_col].values if signal_col in df.columns else np.zeros(n, dtype=int)
    long_bases = df["kinetic_long_base"].values if "kinetic_long_base" in df.columns else np.full(n, np.nan)
    short_bases = df["kinetic_short_base"].values if "kinetic_short_base" in df.columns else np.full(n, np.nan)

    cash = float(bt_cfg.initial_capital)
    position = None
    pending = None  # side to enter at next bar open
    trades: List[Dict] = []
    equity_curve = np.zeros(n)

    for i in range(n):
        # 1) Execute pending at this bar's open
        if position is None and pending is not None:
            side = pending
            entry_price = float(opens[i])
            atr_val = float(atrs[i]) if atrs[i] > 0 else 1e-6
            entry_net = apply_cost(entry_price, side, risk_cfg, is_entry=True)
            if entry_net <= 0:
                pending = None
            else:
                size = (cash * bt_cfg.position_pct) / entry_net
                stop = compute_stop(entry_price, side, atr_val, risk_cfg)
                tp = compute_take_profit(entry_price, side, atr_val, risk_cfg)
                if side == -1:
                    tp = -np.inf  # shorts have no fixed TP
                elif bt_cfg.exit_mode != "atr_spec":
                    # Per spec: kinetic_trail/kinetic_baseline/etc. have NO fixed TP for longs.
                    tp = np.inf
                cash -= side * entry_net * size  # long: pay; short: receive
                position = {
                    "entry_price": entry_price,
                    "entry_net": entry_net,
                    "side": side,
                    "stop": stop,
                    "tp": tp,
                    "entry_idx": i,
                    "entry_time": df["open_time"].iloc[i],
                    "size": size,
                    "long_base": float(long_bases[i]) if i < n else np.nan,
                    "short_base": float(short_bases[i]) if i < n else np.nan,
                }
                pending = None

        # 2) Check exit on this bar (using high/low)
        if position is not None:
            side = position["side"]
            # Update trailing stop using PREVIOUS bar's hist/atr (no lookahead)
            if i - 1 > position["entry_idx"] and i >= 1:
                # Also pass the previous bar's kinetic baseline (no lookahead).
                if i - 1 < n:
                    position["long_base"] = float(long_bases[i - 1])
                    position["short_base"] = float(short_bases[i - 1])
                    position["_ref_close"] = float(closes[i - 1])
                _update_trail(position, float(hists[i - 1]), float(atrs[i - 1]),
                              bt_cfg.exit_mode, str(regimes[i]))
            stop = position["stop"]
            tp = position["tp"]
            exit_price = None
            exit_reason = None
            if side == 1:
                if lows[i] <= stop:
                    exit_price = stop
                    exit_reason = "stop"
                elif tp != np.inf and highs[i] >= tp:
                    exit_price = tp
                    exit_reason = "tp"
            else:
                if highs[i] >= stop:
                    exit_price = stop
                    exit_reason = "stop"
                elif tp != -np.inf and lows[i] <= tp:
                    exit_price = tp
                    exit_reason = "tp"

            if exit_price is not None:
                net_exit = apply_cost(exit_price, side, risk_cfg, is_entry=False)
                cash += side * net_exit * position["size"]
                pnl = side * (net_exit - position["entry_net"]) * position["size"]
                trades.append({
                    "entry_time": position["entry_time"],
                    "exit_time": df["open_time"].iloc[i],
                    "side": side,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "entry_net": position["entry_net"],
                    "exit_net": net_exit,
                    "size": position["size"],
                    "pnl": pnl,
                    "reason": exit_reason,
                })
                position = None

        # 3) Set new pending from this bar's signal (executes next bar open)
        if position is None and pending is None:
            try:
                sig = int(signals[i])
            except Exception:
                sig = 0
            if sig > 0 and bt_cfg.allow_long:
                pending = 1
            elif sig < 0 and bt_cfg.allow_short:
                pending = -1

        # 4) Mark-to-market equity
        if position is not None:
            equity_curve[i] = cash + position["side"] * closes[i] * position["size"]
        else:
            equity_curve[i] = cash

    # Force-close any open position at last bar close (no survivorship in metrics)
    if position is not None:
        side = position["side"]
        exit_price = float(closes[-1])
        net_exit = apply_cost(exit_price, side, risk_cfg, is_entry=False)
        cash += side * net_exit * position["size"]
        pnl = side * (net_exit - position["entry_net"]) * position["size"]
        trades.append({
            "entry_time": position["entry_time"],
            "exit_time": df["open_time"].iloc[-1],
            "side": side,
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "entry_net": position["entry_net"],
            "exit_net": net_exit,
            "size": position["size"],
            "pnl": pnl,
            "reason": "eod",
        })
        equity_curve[-1] = cash

    df["equity"] = equity_curve
    return df, trades, cash


def compute_metrics(trades: List[Dict], equity_curve: np.ndarray,
                    initial_capital: float = 100000.0,
                    bars_per_year: int = 365 * 6) -> Dict:
    """Compute summary metrics.
    bars_per_year default for 4h bars (6 per day * 365).
    """
    eq = np.asarray(equity_curve, dtype=float)
    if len(eq) < 2:
        return {"net_return": 0.0, "sharpe": 0.0, "n_trades": len(trades),
                "win_rate": 0.0, "max_dd": 0.0, "final_equity": float(eq[-1]) if len(eq) else initial_capital}
    rets = np.diff(eq) / np.where(eq[:-1] == 0, 1e-9, eq[:-1])
    rets = rets[np.isfinite(rets)]
    if rets.std() > 1e-12:
        sharpe = float(np.sqrt(bars_per_year) * rets.mean() / rets.std())
    else:
        sharpe = 0.0
    final = float(eq[-1])
    net_ret = (final - initial_capital) / initial_capital
    wins = sum(1 for t in trades if t["pnl"] > 0)
    win_rate = wins / len(trades) if trades else 0.0
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.where(peak == 0, 1e-9, peak)
    max_dd = float(dd.min())
    return {
        "net_return": float(net_ret),
        "sharpe": sharpe,
        "n_trades": len(trades),
        "win_rate": float(win_rate),
        "max_dd": max_dd,
        "final_equity": final,
    }
