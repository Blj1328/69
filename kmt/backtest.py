"""Backtest engine with pending-signal + multi exit-mode support.

pending_signal: signal at bar i close -> order fills at bar i+1 open (lookahead-safe).

Exit modes:
    atr_spec       : fixed 1.5*ATR stop + 3*ATR TP
    kinetic_trail  : kinetic bottom line trailing stop, NO fixed TP
    kinetic_atr    : kinetic + ATR floor (kept for comparison; weaker per baseline)
    adaptive       : switch by regime (kinetic_trail in trending, atr_spec otherwise)
    asymmetry      : asymmetry long/short stop and tp multipliers

Critical: short TP must be -np.inf in no-TP modes. Using +inf would make
    `low <= +inf` always True -> exit at entry bar (bug).
apply_cost at exit uses position["side"] directly (NOT negated).
"""
import numpy as np
import pandas as pd
from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_song", "kinetic_atr", "adaptive", "asymmetry"]


def _determine_tp(exit_mode: str, side: int, entry: float, atr_value: float,
                  risk_cfg: RiskConfig, df: pd.DataFrame, idx: int) -> float:
    if exit_mode == "atr_spec":
        return compute_take_profit(entry, side, atr_value, risk_cfg)
    if exit_mode in ("kinetic_trail", "kinetic_song", "kinetic_atr"):
        # no fixed TP; use inf (long: high>=inf never True; short: low<=-inf never True)
        return np.inf if side == 1 else -np.inf
    if exit_mode == "adaptive":
        regime_col = df.get("signal_regime")
        regime = int(regime_col.iloc[idx]) if regime_col is not None else 0
        if regime != 0:  # trending -> trail (no fixed TP)
            return np.inf if side == 1 else -np.inf
        else:
            return compute_take_profit(entry, side, atr_value, risk_cfg)
    if exit_mode == "asymmetry":
        if side == 1:
            # tighter TP for long
            return entry + 2.0 * atr_value
        else:
            # no TP for short (let shorts run in downtrend - alpha source)
            return -np.inf
    return compute_take_profit(entry, side, atr_value, risk_cfg)


def _initial_trail_stop(entry: float, side: int, atr_value: float,
                        risk_cfg: RiskConfig) -> float:
    return compute_stop(entry, side, atr_value, risk_cfg)


def backtest(df: pd.DataFrame, kinetic_cfg, risk_cfg: RiskConfig,
             exit_mode: str = "kinetic_trail",
             signal_col: str = "signal_lenient",
             initial_capital: float = 100000.0) -> dict:
    """Single-symbol backtest with indicators+signals already computed.

    Returns dict with: equity, net_return (%), trades (DataFrame),
        n_trades, returns_series (per-bar equity pct change).
    """
    if exit_mode not in EXIT_MODES:
        raise ValueError(f"unknown exit_mode {exit_mode}; expected one of {EXIT_MODES}")

    df = df.copy().reset_index(drop=True)
    n = len(df)
    if n < 5:
        return {"equity": initial_capital, "net_return": 0.0,
                "trades": pd.DataFrame(), "n_trades": 0,
                "returns_series": pd.Series(dtype=float)}

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    signals = df[signal_col].values if signal_col in df else np.zeros(n, dtype=int)
    open_times = df["open_time"].values

    position = None
    trades = []
    equity = initial_capital
    equity_curve = np.full(n, equity, dtype=float)
    bar_returns = np.zeros(n, dtype=float)

    for i in range(1, n):
        # 1) Entry: pending signal from bar i-1 fills at bar i open
        if position is None and signals[i - 1] != 0:
            side = int(signals[i - 1])
            entry_price = float(opens[i])
            atr_value = float(atrs[i]) if not np.isnan(atrs[i]) else 0.0
            if atr_value > 0:
                entry_adj = apply_cost(entry_price, side, risk_cfg, is_entry=True)
                stop = _initial_trail_stop(entry_price, side, atr_value, risk_cfg)
                tp = _determine_tp(exit_mode, side, entry_price, atr_value, risk_cfg, df, i - 1)
                position = {
                    "side": side,
                    "entry_price": entry_price,
                    "entry_adj": entry_adj,
                    "entry_idx": i,
                    "entry_time": open_times[i],
                    "stop": stop,
                    "tp": tp,
                    "trail_anchor": float(closes[i]),
                }

        # 2) Exit check using bar i high/low
        if position is not None:
            side = position["side"]
            exit_price = None
            reason = None
            if side == 1:  # long
                if lows[i] <= position["stop"]:
                    exit_price = position["stop"]
                    reason = "stop"
                elif position["tp"] != np.inf and highs[i] >= position["tp"]:
                    exit_price = position["tp"]
                    reason = "tp"
            else:  # short
                if highs[i] >= position["stop"]:
                    exit_price = position["stop"]
                    reason = "stop"
                elif position["tp"] != -np.inf and lows[i] <= position["tp"]:
                    exit_price = position["tp"]
                    reason = "tp"

            if exit_price is not None:
                adj_exit = apply_cost(exit_price, side, risk_cfg, is_entry=False)
                ret = side * (adj_exit - position["entry_adj"]) / position["entry_adj"]
                prev_eq = equity
                equity *= (1 + ret)
                bar_returns[i] = (equity / prev_eq - 1) if prev_eq > 0 else 0.0
                trades.append({
                    "entry_idx": position["entry_idx"],
                    "exit_idx": i,
                    "side": side,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "return": ret,
                    "reason": reason,
                    "entry_time": position["entry_time"],
                    "exit_time": open_times[i],
                })
                position = None

        # 3) Update kinetic trail stop (if position still open)
        if position is not None:
            side = position["side"]
            atr_i = float(atrs[i]) if not np.isnan(atrs[i]) else 0.0
            if atr_i > 0:
                if exit_mode == "kinetic_song":
                    # 宋健毅 动能底线: stop = LOW (long) / HIGH (short) of bar (i-3)
                    # Only tighten (never loosen). Initial stop is 1.5*ATR for safety.
                    lookback = 3
                    ref_idx = i - lookback
                    if ref_idx >= 0:
                        if side == 1:
                            new_stop = float(lows[ref_idx])
                            if new_stop > position["stop"]:
                                position["stop"] = new_stop
                        else:
                            new_stop = float(highs[ref_idx])
                            if new_stop < position["stop"]:
                                position["stop"] = new_stop
                elif exit_mode in ("kinetic_trail", "kinetic_atr", "adaptive", "asymmetry"):
                    if side == 1:
                        new_anchor = max(position["trail_anchor"], float(closes[i]))
                        position["trail_anchor"] = new_anchor
                        if exit_mode == "kinetic_atr":
                            new_stop = new_anchor - max(1.0 * atr_i,
                                                         kinetic_cfg and 1.5 * atr_i or 1.0 * atr_i)
                        else:
                            new_stop = new_anchor - 1.0 * atr_i
                        if new_stop > position["stop"]:
                            position["stop"] = new_stop
                    else:
                        new_anchor = min(position["trail_anchor"], float(closes[i]))
                        position["trail_anchor"] = new_anchor
                        if exit_mode == "kinetic_atr":
                            new_stop = new_anchor + 1.5 * atr_i
                        else:
                            new_stop = new_anchor + 1.0 * atr_i
                        if new_stop < position["stop"]:
                            position["stop"] = new_stop

        equity_curve[i] = equity

    # Close any remaining position at last close
    if position is not None:
        i = n - 1
        exit_price = float(closes[i])
        adj_exit = apply_cost(exit_price, position["side"], risk_cfg, is_entry=False)
        ret = position["side"] * (adj_exit - position["entry_adj"]) / position["entry_adj"]
        prev_eq = equity
        equity *= (1 + ret)
        bar_returns[i] = (equity / prev_eq - 1) if prev_eq > 0 else 0.0
        trades.append({
            "entry_idx": position["entry_idx"],
            "exit_idx": i,
            "side": position["side"],
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "return": ret,
            "reason": "end",
            "entry_time": position["entry_time"],
            "exit_time": open_times[i],
        })
        position = None
        equity_curve[i] = equity

    trades_df = pd.DataFrame(trades)
    returns_series = pd.Series(bar_returns, index=df["open_time"])
    return {
        "equity": equity,
        "net_return": (equity / initial_capital - 1) * 100,
        "trades": trades_df,
        "n_trades": len(trades),
        "returns_series": returns_series,
        "equity_curve": pd.Series(equity_curve, index=df["open_time"]),
    }


def sharpe(returns: pd.Series, periods_per_year: int = 2190) -> float:
    """Annualized Sharpe ratio from bar-level returns.

    For 4h bars: 6 bars/day * 365 = 2190 bars/year.
    """
    if returns is None or len(returns) == 0:
        return 0.0
    r = returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(periods_per_year))


def sharpe_from_equity(equity_curve: pd.Series, periods_per_year: int = 365) -> float:
    """Daily-resampled Sharpe from bar-level equity curve.

    More robust than bar-level Sharpe for strategies with sparse trades,
    because it captures intra-trade volatility.
    """
    if equity_curve is None or len(equity_curve) == 0:
        return 0.0
    eq = equity_curve.dropna()
    if len(eq) < 2:
        return 0.0
    # Resample to daily (take last value of each day)
    try:
        daily = eq.resample("1D").last().dropna()
    except Exception:
        daily = eq
    if len(daily) < 2:
        return 0.0
    daily_ret = daily.pct_change().dropna()
    if len(daily_ret) < 2 or daily_ret.std() == 0:
        return 0.0
    return float(daily_ret.mean() / daily_ret.std() * np.sqrt(periods_per_year))
