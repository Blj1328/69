"""Event-driven backtester with pending-signal anti-lookahead and exit-mode switch.

Pending-signal mechanism:
    Signal detected at bar i CLOSE -> pending order placed -> filled at bar
    i+1 OPEN (with realistic cost). Cannot leak intra-bar info.

Exit modes:
    atr_spec       fixed 1.5*ATR stop + 3*ATR take-profit (both sides)
    kinetic_trail  kinetic baseline trailing stop, no fixed TP
                   long  : tp = +inf (high >= +inf never true  -> never hit)
                   short : tp = -inf (low  <= -inf never true  -> never hit)
                   NOTE: short tp must be -inf, not +inf! Using +inf would
                         make `low <= +inf` always true -> exit on entry bar.
    kinetic_atr    (alias variant) kinetic trail + ATR fallback
    adaptive       (placeholder) picks mode by regime
    asymmetry      asymmetric: short 2ATR stop + 4ATR tp, long 1.5/3 ATR

Cost on exit uses position['side'] without negation (the side is fixed at
entry and the exit is the opposite cash flow, handled by apply_cost).
"""

from typing import Optional
import numpy as np
import pandas as pd

from .risk import compute_stop, compute_take_profit, apply_cost


def _kinetic_floor_long(low_3_prior: pd.Series, idx: int, w: int = 3):
    """True '3号K线' kinetic floor for long: the low of the bar `w` bars before idx.
    Falls back to entry if not enough history.
    """
    j = idx - w
    if j < 0:
        return None
    return low_3_prior.iloc[j] if not np.isnan(low_3_prior.iloc[j]) else None


def backtest(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    indicators: pd.DataFrame,
    rc,
    exit_mode: str = "kinetic_trail",
    position_size: float = 1.0,
    signal_col: str = "signal_lenient",
    bars_per_year: int = 2190,
) -> dict:
    """Run event-driven backtest.

    Returns dict with:
        trades         list[dict]
        equity_curve   np.ndarray  (mark-to-market per bar)
        total_return   float
        n_trades       int
        win_rate       float
        sharpe         float  (annualized from bar returns)
        max_dd         float  (max drawdown)
    """
    n = len(df)
    if n == 0:
        return _empty_result()

    opens = df["open"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    open_times = df["open_time"].values

    sig = signals[signal_col].values.astype(int) if signal_col in signals else signals["signal"].values.astype(int)
    atr_arr = indicators["atr"].values.astype(float)
    ema52_arr = indicators["ema52"].values.astype(float)
    low_series = df["low"]
    high_series = df["high"]

    position = None
    pending = None
    trades = []
    # mark-to-market equity per bar (fractional, start = 1.0)
    equity = np.ones(n)
    realized = 1.0

    def _pnl_pct(entry_net, exit_net, side):
        if side == 1:
            return (exit_net - entry_net) / entry_net
        else:
            return (entry_net - exit_net) / entry_net

    for i in range(n):
        # 1) pending entry fills at this bar's open
        if pending is not None and position is None:
            # use ATR known at signal bar (i-1) to be safe
            atr_value = atr_arr[pending["signal_idx"]] if atr_arr[pending["signal_idx"]] > 0 else atr_arr[i]
            if not np.isfinite(atr_value) or atr_value <= 0:
                pending = None
            else:
                raw_entry = opens[i]
                entry_net = apply_cost(raw_entry, pending["side"], rc, is_entry=True)
                stop = compute_stop(entry_net, pending["side"], atr_value, rc)
                tp = compute_take_profit(entry_net, pending["side"], atr_value, rc)

                # kinetic_trail mode: disable TP via +/- inf (no fixed take profit)
                if exit_mode == "kinetic_trail":
                    if pending["side"] == 1:
                        tp = np.inf   # high >= +inf  never true  -> long never hits TP
                    else:
                        tp = -np.inf  # low  <= -inf  never true  -> short never hits TP
                elif exit_mode == "kinetic_atr":
                    # use ATR as a backstop floor
                    if pending["side"] == 1:
                        tp = np.inf
                    else:
                        tp = -np.inf
                # Round 7 (H7): asymmetry — 空头更宽容 (2ATR 止损 + 4ATR 止盈)
                # 理论: 下跌市波动大, 空头需更宽容止损避免被震出; spec "真实alpha在下跌市做空"
                elif exit_mode == "asymmetry":
                    if pending["side"] == -1:
                        # short: 2ATR stop + 4ATR tp (更宽容)
                        stop = entry_net + 2.0 * atr_value
                        tp = entry_net - 4.0 * atr_value
                    # long: keep default 1.5ATR stop + 3ATR tp

                # initial kinetic floor = entry price (will be updated by trail)
                position = {
                    "side": int(pending["side"]),
                    "entry": entry_net,
                    "stop": stop,
                    "tp": tp,
                    "entry_idx": i,
                    "signal_idx": pending["signal_idx"],
                    "kinetic_floor": entry_net,
                }
                pending = None

        # 2) check exits on this bar's high/low
        if position is not None:
            exited = False
            exit_price_raw = None
            exit_reason = None

            # update kinetic floor BEFORE checking stop (use prior bar's ema52 / 3号K线 low)
            if exit_mode in ("kinetic_trail", "kinetic_atr") and i > 0:
                if position["side"] == 1:
                    # long: trail UP using max of (current kinetic floor, ema52[i-1]*buffer)
                    ema_ref = ema52_arr[i - 1]
                    if np.isfinite(ema_ref) and ema_ref > 0:
                        candidate = ema_ref * 0.998
                        if candidate > position["kinetic_floor"]:
                            position["kinetic_floor"] = candidate
                        # also tighten stop toward kinetic floor (never loosen)
                        if position["kinetic_floor"] > position["stop"]:
                            position["stop"] = position["kinetic_floor"]
                else:
                    ema_ref = ema52_arr[i - 1]
                    if np.isfinite(ema_ref) and ema_ref > 0:
                        candidate = ema_ref * 1.002
                        if candidate < position["kinetic_floor"] or position["kinetic_floor"] == position["entry"]:
                            position["kinetic_floor"] = candidate
                        if position["kinetic_floor"] < position["stop"]:
                            position["stop"] = position["kinetic_floor"]

            # stop loss
            if position["side"] == 1:
                if np.isfinite(position["stop"]) and lows[i] <= position["stop"]:
                    exit_price_raw = position["stop"]
                    exit_reason = "stop"
                    exited = True
                elif exit_mode not in ("kinetic_trail", "kinetic_atr") and np.isfinite(position["tp"]) and highs[i] >= position["tp"]:
                    exit_price_raw = position["tp"]
                    exit_reason = "tp"
                    exited = True
            else:
                if np.isfinite(position["stop"]) and highs[i] >= position["stop"]:
                    exit_price_raw = position["stop"]
                    exit_reason = "stop"
                    exited = True
                elif exit_mode not in ("kinetic_trail", "kinetic_atr") and np.isfinite(position["tp"]) and lows[i] <= position["tp"]:
                    exit_price_raw = position["tp"]
                    exit_reason = "tp"
                    exited = True

            if exited:
                exit_net = apply_cost(exit_price_raw, position["side"], rc, is_entry=False)
                pnl = _pnl_pct(position["entry"], exit_net, position["side"])
                realized *= (1.0 + pnl * position_size)
                trades.append({
                    "entry_idx": position["entry_idx"],
                    "exit_idx": i,
                    "side": position["side"],
                    "entry": position["entry"],
                    "exit": exit_net,
                    "pnl": pnl * position_size,
                    "reason": exit_reason,
                    "entry_time": int(open_times[position["entry_idx"]]),
                    "exit_time": int(open_times[i]),
                })
                position = None

        # 3) mark-to-market equity for this bar
        if position is not None:
            # use close as MTM
            mtm_price = closes[i]
            mtm_net = apply_cost(mtm_price, position["side"], rc, is_entry=False)
            unreal = _pnl_pct(position["entry"], mtm_net, position["side"]) * position_size
            equity[i] = realized * (1.0 + unreal)
        else:
            equity[i] = realized

        # 4) detect new signal (only if flat and no pending) -> pending for next bar
        if position is None and pending is None and i + 1 < n:
            if sig[i] != 0:
                pending = {"side": int(sig[i]), "signal_idx": i}

    # close any open position at last bar close
    if position is not None:
        exit_price_raw = closes[-1]
        exit_net = apply_cost(exit_price_raw, position["side"], rc, is_entry=False)
        pnl = _pnl_pct(position["entry"], exit_net, position["side"])
        realized *= (1.0 + pnl * position_size)
        trades.append({
            "entry_idx": position["entry_idx"],
            "exit_idx": n - 1,
            "side": position["side"],
            "entry": position["entry"],
            "exit": exit_net,
            "pnl": pnl * position_size,
            "reason": "eod",
            "entry_time": int(open_times[position["entry_idx"]]),
            "exit_time": int(open_times[-1]),
        })
        position = None
        equity[-1] = realized

    # metrics
    total_return = float(realized - 1.0)
    pnls = np.array([t["pnl"] for t in trades]) if trades else np.array([])
    n_trades = len(trades)
    win_rate = float((pnls > 0).mean()) if len(pnls) > 0 else 0.0

    # sharpe from per-bar equity returns
    eq = np.asarray(equity, dtype=float)
    rets = np.diff(np.log(eq))
    rets = rets[np.isfinite(rets)]
    if len(rets) > 1 and rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(bars_per_year))
    else:
        sharpe = 0.0

    # max drawdown
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    max_dd = float(dd.min()) if len(dd) > 0 else 0.0

    return {
        "trades": trades,
        "equity_curve": eq,
        "total_return": total_return,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "sharpe": sharpe,
        "max_dd": max_dd,
    }


def _empty_result() -> dict:
    return {
        "trades": [],
        "equity_curve": np.array([1.0]),
        "total_return": 0.0,
        "n_trades": 0,
        "win_rate": 0.0,
        "sharpe": 0.0,
        "max_dd": 0.0,
    }
