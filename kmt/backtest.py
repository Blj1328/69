"""Backtest engine with pending-signal (no lookahead) and exit modes.

Key correctness points:
  * pending_signal: a signal fired at bar i (close) is filled at bar i+1 OPEN.
  * stop/tp at entry use the signal bar's ATR (known at signal close, no lookahead).
  * exit apply_cost receives position['side'] (NOT negated), is_entry=False.
  * no-tp modes use tp=+inf for long, tp=-inf for short (so the tp test never
    fires). Using +inf for a short would make `low <= +inf` always True -> enter
    then immediately exit. Hence short no-tp MUST be -inf.
  * mark-to-market equity curve for meaningful Sharpe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost
from .indicators import KineticConfig

BARS_PER_YEAR_4H = 365 * 6  # 6 bars/day


def _exit_price_long(bar_open, bar_high, bar_low, stop, tp):
    """Returns (exit_price_raw, reason) or (None, None). Stop priority on tie."""
    # stop first
    if bar_low <= stop:
        return (min(bar_open, stop) if bar_open <= stop else stop), "stop"
    if np.isfinite(tp) and bar_high >= tp:
        return (max(bar_open, tp) if bar_open >= tp else tp), "tp"
    if not np.isfinite(tp) and tp == np.inf and bar_high >= tp:
        return None, None  # never
    return None, None


def _exit_price_short(bar_open, bar_high, bar_low, stop, tp):
    if bar_high >= stop:
        return (max(bar_open, stop) if bar_open >= stop else stop), "stop"
    if np.isfinite(tp) and bar_low <= tp:
        return (min(bar_open, tp) if bar_open <= tp else tp), "tp"
    if not np.isfinite(tp) and tp == -np.inf and bar_low <= tp:
        return None, None  # never
    return None, None


def backtest(df: pd.DataFrame, kcfg: KineticConfig, rcfg: RiskConfig,
             exit_mode: str = "kinetic_trail",
             signal_col: str = "signal",
             regime_filter: bool = False,
             regime_col: str = "signal_regime",
             position_size: float = 1.0) -> dict:
    """Run a long/short backtest. Returns metrics + trade list.

    exit_mode:
      atr_spec       : fixed 1.5*ATR stop + 3*ATR tp (short HAS tp).
      kinetic_trail  : momentum-gated ATR trailing stop, NO fixed tp
                       (long tp=+inf, short tp=-inf).
      kinetic_atr    : kinetic_trail trail + ATR hard stop floor (validated-bad, kept for ref).
      adaptive       : widen stop when adx high (validated-bad).
      asymmetry      : tighter short stop (validated-bad).
    """
    df = df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        return _empty_result()

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    hists = df["hist"].values if "hist" in df.columns else np.zeros(n)
    adxs = df["adx"].values if "adx" in df.columns else np.zeros(n)
    sigs = df[signal_col].values if signal_col in df.columns else np.zeros(n)
    regime = df[regime_col].values if regime_col and regime_col in df.columns else np.ones(n)

    k_stop = rcfg.stop_atr_mult
    k_tp = rcfg.tp_atr_mult

    pending = 0          # side to enter at next bar open
    pending_atr = np.nan  # ATR captured at signal bar (no lookahead)
    pos = None           # open position dict or None
    realized = 1.0
    equity_curve = np.ones(n)
    trades = []

    for i in range(n):
        # 1) fill pending entry at this bar's open
        if pending != 0 and pos is None:
            side = int(pending)
            entry_raw = opens[i]
            atr_v = pending_atr if np.isfinite(pending_atr) else atrs[i]
            entry_eff = apply_cost(entry_raw, side, rcfg, is_entry=True)

            if exit_mode == "atr_spec":
                stop = compute_stop(entry_raw, side, atr_v, rcfg)
                tp = compute_take_profit(entry_raw, side, atr_v, rcfg)
                trail_active = False
                kline_mode = False
            elif exit_mode == "kinetic_line":
                # structural 动能底线 exit: 3号K线 low/high, no fixed tp.
                # initial hard stop = 1.5*ATR until first structural line forms.
                stop = compute_stop(entry_raw, side, atr_v, rcfg)
                tp = np.inf if side == 1 else -np.inf
                trail_active = False
                kline_mode = True
            elif exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                # momentum-gated trailing stop, no fixed tp
                stop = compute_stop(entry_raw, side, atr_v, rcfg)
                tp = np.inf if side == 1 else -np.inf
                trail_active = True
                kline_mode = False
                if exit_mode == "asymmetry" and side == -1:
                    # tighter short stop
                    stop = entry_raw + (k_stop * 0.75) * atr_v
            else:
                stop = compute_stop(entry_raw, side, atr_v, rcfg)
                tp = np.inf if side == 1 else -np.inf
                trail_active = True
                kline_mode = False

            pos = {
                "side": side, "entry_raw": entry_raw, "entry_eff": entry_eff,
                "stop": stop, "tp": tp, "entry_bar": i, "atr": atr_v,
                "trail_active": trail_active, "peak": entry_raw,
                "kline_mode": kline_mode, "leg_extreme_bar": i,
            }
            pending = 0
            pending_atr = np.nan

        # 2) check exits for open position during bar i
        if pos is not None:
            side = pos["side"]
            if side == 1:
                ep, reason = _exit_price_long(opens[i], highs[i], lows[i], pos["stop"], pos["tp"])
            else:
                ep, reason = _exit_price_short(opens[i], highs[i], lows[i], pos["stop"], pos["tp"])
            if ep is not None:
                exit_eff = apply_cost(ep, side, rcfg, is_entry=False)
                if side == 1:
                    ret = (exit_eff / pos["entry_eff"]) - 1.0
                else:
                    ret = (pos["entry_eff"] / exit_eff) - 1.0
                realized *= (1.0 + ret * position_size)
                trades.append({
                    "side": side, "entry_bar": pos["entry_bar"], "exit_bar": i,
                    "entry": pos["entry_raw"], "exit": ep, "reason": reason,
                    "ret": ret, "entry_eff": pos["entry_eff"], "exit_eff": exit_eff,
                })
                pos = None

        # 3) mark-to-market equity
        if pos is not None:
            side = pos["side"]
            c_eff = apply_cost(closes[i], side, rcfg, is_entry=False)
            if side == 1:
                unreal = (c_eff / pos["entry_eff"]) - 1.0
            else:
                unreal = (pos["entry_eff"] / c_eff) - 1.0
            equity_curve[i] = realized * (1.0 + unreal * position_size)
        else:
            equity_curve[i] = realized

        # 4) update trailing stop for next bar (using bar i close/hist, lookahead-free)
        if pos is not None and pos["trail_active"]:
            atr_j = atrs[i] if np.isfinite(atrs[i]) else pos["atr"]
            if pos["side"] == 1:
                # trail only while kinetic energy bullish
                if hists[i] > 0:
                    new_stop = closes[i] - k_stop * atr_j
                    pos["stop"] = max(pos["stop"], new_stop)
                # kinetic_atr: keep an ATR hard floor too (validated-bad variant)
                if exit_mode == "kinetic_atr":
                    floor = closes[i] - (k_stop * 1.5) * atr_j
                    pos["stop"] = max(pos["stop"], floor)
                if exit_mode == "adaptive" and adxs[i] > 30:
                    # widen (loosen) trail in strong trends -> let it run
                    pass
            else:
                if hists[i] < 0:
                    new_stop = closes[i] + k_stop * atr_j
                    pos["stop"] = min(pos["stop"], new_stop)
                if exit_mode == "kinetic_atr":
                    floor = closes[i] + (k_stop * 1.5) * atr_j
                    pos["stop"] = min(pos["stop"], floor)

        # 4b) structural 动能底线 update (Song Jianyi): 0号K线 = first candle in
        # the current leg failing to make a new extreme; line = 3号K线 low (long)
        # / high (short). Stop ratchets toward structure, never loosens.
        if pos is not None and pos.get("kline_mode"):
            eb = pos["entry_bar"]
            if i > eb:  # need at least one bar after entry
                if pos["side"] == 1:
                    # new high leg?
                    if highs[i] > highs[pos["leg_extreme_bar"]]:
                        pos["leg_extreme_bar"] = i
                    # 0号K线: high failed to make new high vs prior bar
                    elif highs[i] < highs[i - 1] and (i - 3) >= eb:
                        line = lows[i - 3]
                        if np.isfinite(line):
                            pos["stop"] = max(pos["stop"], line)
                else:
                    if lows[i] < lows[pos["leg_extreme_bar"]]:
                        pos["leg_extreme_bar"] = i
                    elif lows[i] > lows[i - 1] and (i - 3) >= eb:
                        line = highs[i - 3]
                        if np.isfinite(line):
                            pos["stop"] = min(pos["stop"], line)

        # 5) set pending signal from bar i's signal (fills at bar i+1 open)
        if pos is None and pending == 0 and i + 1 < n:
            s = int(sigs[i])
            if s != 0 and (not regime_filter or regime[i] == 1):
                pending = s
                pending_atr = atrs[i] if np.isfinite(atrs[i]) else np.nan

    # close any open position at the last close
    if pos is not None:
        side = pos["side"]
        ep = closes[-1]
        exit_eff = apply_cost(ep, side, rcfg, is_entry=False)
        if side == 1:
            ret = (exit_eff / pos["entry_eff"]) - 1.0
        else:
            ret = (pos["entry_eff"] / exit_eff) - 1.0
        realized *= (1.0 + ret * position_size)
        trades.append({
            "side": side, "entry_bar": pos["entry_bar"], "exit_bar": n - 1,
            "entry": pos["entry_raw"], "exit": ep, "reason": "eod",
            "ret": ret, "entry_eff": pos["entry_eff"], "exit_eff": exit_eff,
        })
        equity_curve[-1] = realized
        pos = None

    return _summarize(equity_curve, trades, df)


def _summarize(equity_curve, trades, df):
    eq = np.asarray(equity_curve, dtype=float)
    net = float(eq[-1] / eq[0] - 1.0) if eq[0] != 0 else 0.0
    rets = np.diff(eq) / eq[:-1]
    rets = rets[np.isfinite(rets)]
    if len(rets) > 1 and rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(BARS_PER_YEAR_4H))
    else:
        sharpe = 0.0
    n_long = sum(1 for t in trades if t["side"] == 1)
    n_short = sum(1 for t in trades if t["side"] == -1)
    wins = sum(1 for t in trades if t["ret"] > 0)
    return {
        "net": net, "sharpe": sharpe, "n_trades": len(trades),
        "n_long": n_long, "n_short": n_short,
        "win_rate": wins / len(trades) if trades else 0.0,
        "trades": trades, "equity_curve": eq,
        "n_bars": len(eq),
    }


def _empty_result():
    return {"net": 0.0, "sharpe": 0.0, "n_trades": 0, "n_long": 0, "n_short": 0,
            "win_rate": 0.0, "trades": [], "equity_curve": np.array([1.0]),
            "n_bars": 1}
