"""kmt.backtest: pending-signal backtest with multiple exit modes.

Key anti-lookahead mechanisms:
- pending_signal: signal at bar i close → execute at bar i+1 open
- concordance uses close_time searchsorted (only already-closed higher-TF bars)

Exit modes:
- atr_spec: 1.5*ATR stop + 3*ATR TP
- kinetic_trail: kinetic-floor trailing stop, NO fixed TP (longs tp=+inf, shorts tp=-inf)
- kinetic_atr / adaptive / asymmetry: variants (kept for comparison)
Shorts always use tp=-np.inf when no TP (using +inf would make low<=+inf always True → instant exit).
"""
import numpy as np
import pandas as pd
from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


def backtest(df: pd.DataFrame, cfg_risk: RiskConfig,
             signal_col: str = 'signal_lenient',
             exit_mode: str = 'kinetic_trail',
             trail_atr_mult: float = 2.0,
             position_size: float = 1.0) -> pd.DataFrame:
    """Run backtest. Returns trades DataFrame."""
    df = df.copy()
    n = len(df)
    if n == 0:
        return pd.DataFrame()

    open_arr = df['open'].values.astype(float)
    high_arr = df['high'].values.astype(float)
    low_arr = df['low'].values.astype(float)
    close_arr = df['close'].values.astype(float)
    atr_arr = df['atr'].values.astype(float) if 'atr' in df.columns else np.full(n, np.nan)
    signal_arr = df[signal_col].values.astype(int) if signal_col in df.columns else np.zeros(n, dtype=int)
    kf_long = df['kinetic_floor_long'].values.astype(float) if 'kinetic_floor_long' in df.columns else np.full(n, np.nan)
    kf_short = df['kinetic_floor_short'].values.astype(float) if 'kinetic_floor_short' in df.columns else np.full(n, np.nan)
    idx_times = df.index

    trades = []
    position = None

    for i in range(n):
        # ---- 1. Manage existing position (check exits at bar i) ----
        if position is not None:
            side = position['side']
            # Update trailing stop using info up to bar i-1 (no lookahead)
            if exit_mode in ('kinetic_trail', 'kinetic_atr', 'adaptive', 'asymmetry') and i > position['entry_bar']:
                atr_i = atr_arr[i - 1]
                if not np.isnan(atr_i) and atr_i > 0:
                    if side == 1:
                        highest = np.nanmax(close_arr[position['entry_bar']:i])
                        new_stop = highest - trail_atr_mult * atr_i
                        position['stop'] = max(position['stop'], new_stop)
                    else:
                        lowest = np.nanmin(close_arr[position['entry_bar']:i])
                        new_stop = lowest + trail_atr_mult * atr_i
                        position['stop'] = min(position['stop'], new_stop)
            elif exit_mode == 'kinetic_floor' and i > position['entry_bar']:
                # Theory-accurate 动能底线: ratchet only when new 0号K线 floor forms
                if side == 1:
                    new_floor = kf_long[i - 1]
                    if (not np.isnan(new_floor)) and new_floor > position['stop']:
                        position['stop'] = new_floor
                else:
                    new_ceiling = kf_short[i - 1]
                    if (not np.isnan(new_ceiling)) and new_ceiling < position['stop']:
                        position['stop'] = new_ceiling

            stop = position['stop']
            tp = position['tp']
            exit_price = None
            exit_reason = None

            # Exit handling with gap protection:
            # Long stop: if open <= stop (gap down) → exit at open; elif low <= stop → exit at stop
            # Short stop: if open >= stop (gap up) → exit at open; elif high >= stop → exit at stop
            if side == 1:
                if open_arr[i] <= stop:
                    exit_price = open_arr[i]
                    exit_reason = 'stop_gap'
                elif low_arr[i] <= stop:
                    exit_price = stop
                    exit_reason = 'stop'
                elif not np.isinf(tp) and high_arr[i] >= tp:
                    exit_price = tp
                    exit_reason = 'tp'
            else:
                if open_arr[i] >= stop:
                    exit_price = open_arr[i]
                    exit_reason = 'stop_gap'
                elif high_arr[i] >= stop:
                    exit_price = stop
                    exit_reason = 'stop'
                elif not np.isinf(tp) and low_arr[i] <= tp:
                    exit_price = tp
                    exit_reason = 'tp'

            if exit_price is not None:
                exit_eff = apply_cost(exit_price, side, cfg_risk, is_entry=False)
                entry_eff = position['entry_eff']
                if side == -1:
                    ret = (entry_eff - exit_eff) / entry_eff
                else:
                    ret = (exit_eff - entry_eff) / entry_eff
                trades.append({
                    'entry_bar': position['entry_bar'],
                    'exit_bar': i,
                    'entry_time': position['entry_time'],
                    'exit_time': idx_times[i],
                    'side': side,
                    'entry_price': position['entry_price'],
                    'exit_price': exit_price,
                    'entry_eff': entry_eff,
                    'exit_eff': exit_eff,
                    'return': ret,
                    'reason': exit_reason,
                })
                position = None

        # ---- 2. Pending signal: signal at bar i-1 → execute at bar i open ----
        if position is None and i > 0:
            sig = signal_arr[i - 1]
            if sig != 0:
                side = int(sig)
                entry_price = open_arr[i]
                atr_value = atr_arr[i - 1]
                if np.isnan(atr_value) or atr_value <= 0:
                    continue

                if exit_mode == 'atr_spec':
                    stop = compute_stop(entry_price, side, atr_value, cfg_risk)
                    tp = compute_take_profit(entry_price, side, atr_value, cfg_risk)
                elif exit_mode == 'kinetic_floor':
                    # Theory-accurate 动能底线: initial stop = current kinetic floor
                    # (fallback to ATR if no floor established yet)
                    if side == 1:
                        floor = kf_long[i - 1]
                        stop = floor if (not np.isnan(floor) and floor > 0 and floor < entry_price) else (entry_price - trail_atr_mult * atr_value)
                        tp = np.inf
                    else:
                        ceiling = kf_short[i - 1]
                        stop = ceiling if (not np.isnan(ceiling) and ceiling > 0 and ceiling > entry_price) else (entry_price + trail_atr_mult * atr_value)
                        tp = -np.inf
                else:
                    # kinetic_trail and variants: trailing stop, no fixed TP
                    if side == 1:
                        stop = entry_price - trail_atr_mult * atr_value
                        tp = np.inf  # high >= +inf is False → no TP
                    else:
                        stop = entry_price + trail_atr_mult * atr_value
                        tp = -np.inf  # low <= -inf is False → no TP (KEY for shorts)

                entry_eff = apply_cost(entry_price, side, cfg_risk, is_entry=True)
                position = {
                    'entry_bar': i,
                    'entry_time': idx_times[i],
                    'entry_price': entry_price,
                    'entry_eff': entry_eff,
                    'side': side,
                    'stop': stop,
                    'tp': tp,
                }

    # Close any open position at the last bar
    if position is not None:
        i = n - 1
        exit_price = close_arr[i]
        exit_eff = apply_cost(exit_price, position['side'], cfg_risk, is_entry=False)
        entry_eff = position['entry_eff']
        if position['side'] == -1:
            ret = (entry_eff - exit_eff) / entry_eff
        else:
            ret = (exit_eff - entry_eff) / entry_eff
        trades.append({
            'entry_bar': position['entry_bar'],
            'exit_bar': i,
            'entry_time': position['entry_time'],
            'exit_time': idx_times[i],
            'side': position['side'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'entry_eff': entry_eff,
            'exit_eff': exit_eff,
            'return': ret,
            'reason': 'eod',
        })

    return pd.DataFrame(trades)


def summarize(trades_df: pd.DataFrame, periods_per_year: int = 6 * 365) -> dict:
    """Compute summary stats. periods_per_year defaults to 4h bars annualized."""
    if trades_df is None or trades_df.empty:
        return {'net_return': 0.0, 'sharpe': 0.0, 'win_rate': 0.0, 'num_trades': 0,
                'avg_return': 0.0, 'max_dd': 0.0}
    returns = trades_df['return'].values.astype(float)
    equity = np.cumprod(1.0 + returns)
    net_return = float(equity[-1] - 1.0)
    if len(returns) > 1:
        mu = np.mean(returns)
        sd = np.std(returns, ddof=1) + 1e-12
        sharpe = float(mu / sd * np.sqrt(len(returns)))
    else:
        sharpe = 0.0
    win_rate = float(np.mean(returns > 0))
    # max drawdown
    running_max = np.maximum.accumulate(equity)
    dd = (equity - running_max) / running_max
    max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0
    return {
        'net_return': net_return,
        'sharpe': sharpe,
        'win_rate': win_rate,
        'num_trades': int(len(returns)),
        'avg_return': float(np.mean(returns)),
        'max_dd': max_dd,
    }
