"""Walk-forward backtest engine with pending_signal mechanism (防前视).

机制:
- 信号bar i收盘挂单 → bar i+1开盘成交 (防前视)
- 大级别共振close_time对齐 (在signals.py中处理)
- 成本: apply_cost round-trip ≈ 0.31%

exit_mode:
- atr_spec:      固定1.5ATR止损 + 3ATR止盈
- kinetic_trail: 动能底线移动止损(20根最低low的max), 无固定止盈
- kinetic_0k:    宋健毅0号K线+3号K线价位作为动能底线(trail只上移/下移), 无固定止盈
- kinetic_atr:   动能底线 + ATR兜底
- adaptive:      自适应
- asymmetry:     不对称止损止盈
"""
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd

from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost


@dataclass
class BacktestConfig:
    exit_mode: str = 'kinetic_trail'
    initial_capital: float = 100000.0
    position_pct: float = 1.0           # 全仓
    kinetic_lookback: int = 20          # 动能底线回看窗口
    bars_per_year: int = 6 * 365        # 4h bar → 2190 bars/year


def run_backtest(df: pd.DataFrame, cfg: BacktestConfig, risk_cfg: RiskConfig) -> Dict:
    """运行单标的回测.

    要求df含列: open/high/low/close/atr/hist/signal
    返回: dict(total_return_pct, sharpe, n_trades, win_rate, trades, equity_curve, final_equity)
    """
    if 'signal' not in df.columns:
        raise ValueError("df必须含'signal'列")
    required = ['open', 'high', 'low', 'close', 'atr', 'signal']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"df缺少列: {col}")

    n = len(df)
    opens = df['open'].values.astype(float)
    highs = df['high'].values.astype(float)
    lows = df['low'].values.astype(float)
    closes = df['close'].values.astype(float)
    signals = df['signal'].values.astype(int)
    atrs = df['atr'].values.astype(float)
    hists = df['hist'].values if 'hist' in df.columns else np.zeros(n)
    # 宋健毅0号K线动能底线 (用于kinetic_0k模式)
    kf_long_arr = df['kinetic_floor_long'].values.astype(float) if 'kinetic_floor_long' in df.columns else np.full(n, np.nan)
    kf_short_arr = df['kinetic_floor_short'].values.astype(float) if 'kinetic_floor_short' in df.columns else np.full(n, np.nan)

    position = None
    pending = None
    trades: List[Dict] = []
    equity = cfg.initial_capital
    equity_curve = np.zeros(n)
    lookback = cfg.kinetic_lookback

    def _initial_kinetic_floor(i: int, side: int) -> float:
        start = max(0, i - lookback + 1)
        if side == 1:
            return float(np.min(lows[start:i + 1]))
        else:
            return float(np.max(highs[start:i + 1]))

    for i in range(n):
        # 1. 挂单成交 (开盘价)
        if pending is not None and position is None:
            sig_bar, pside = pending
            entry_price = opens[i]
            atr_val = atrs[i] if not np.isnan(atrs[i]) else 0.0
            entry_cost = apply_cost(entry_price, pside, risk_cfg, is_entry=True)

            # 止损/止盈
            stop = compute_stop(entry_price, pside, atr_val, risk_cfg)
            if cfg.exit_mode == 'atr_spec':
                tp = compute_take_profit(entry_price, pside, atr_val, risk_cfg)
            elif cfg.exit_mode == 'kinetic_trail':
                # 多头无固定止盈(让动能底线trail), 空头也无固定止盈
                # 关键: 空头tp=-inf, 多头tp=+inf (避免立即离场)
                tp = np.inf if pside == 1 else -np.inf
            elif cfg.exit_mode == 'kinetic_atr':
                tp = compute_take_profit(entry_price, pside, atr_val, risk_cfg)
            elif cfg.exit_mode == 'adaptive':
                tp = compute_take_profit(entry_price, pside, atr_val, risk_cfg)
            elif cfg.exit_mode == 'asymmetry':
                tp = compute_take_profit(entry_price, pside, atr_val, risk_cfg)
            else:
                tp = compute_take_profit(entry_price, pside, atr_val, risk_cfg)

            kf = _initial_kinetic_floor(i, pside)
            # 防止初始kf与止损冲突: kinetic_trail下用kf作为止损
            if cfg.exit_mode == 'kinetic_trail':
                stop = kf  # 动能底线即止损
            elif cfg.exit_mode == 'kinetic_0k':
                # 宋健毅0号K线动能底线: 取入场bar的kinetic_floor
                if pside == 1 and not np.isnan(kf_long_arr[i]):
                    stop = float(kf_long_arr[i])
                elif pside == -1 and not np.isnan(kf_short_arr[i]):
                    stop = float(kf_short_arr[i])
                else:
                    stop = kf  # fallback to rolling

            position = {
                'entry_bar': i,
                'entry_price': entry_price,
                'entry_cost': entry_cost,
                'side': pside,
                'stop': stop,
                'tp': tp,
                'kinetic_floor': kf,
                'atr_at_entry': atr_val,
            }
            pending = None

        # 2. 持仓中: 更新动能底线 & 检查出场
        if position is not None:
            side = position['side']

            # 更新动能底线 (仅向有利方向trail)
            if cfg.exit_mode == 'kinetic_0k':
                # 宋健毅0号K线动能底线: 用预计算的 kf_long/kf_short 序列
                if side == 1 and not np.isnan(kf_long_arr[i]):
                    position['kinetic_floor'] = max(position['kinetic_floor'], float(kf_long_arr[i]))
                    position['stop'] = position['kinetic_floor']
                elif side == -1 and not np.isnan(kf_short_arr[i]):
                    position['kinetic_floor'] = min(position['kinetic_floor'], float(kf_short_arr[i]))
                    position['stop'] = position['kinetic_floor']
            elif cfg.exit_mode in ('kinetic_trail', 'kinetic_atr', 'adaptive', 'asymmetry'):
                start = max(0, i - lookback + 1)
                if side == 1:
                    recent_min = float(np.min(lows[start:i + 1]))
                    position['kinetic_floor'] = max(position['kinetic_floor'], recent_min)
                else:
                    recent_max = float(np.max(highs[start:i + 1]))
                    position['kinetic_floor'] = min(position['kinetic_floor'], recent_max)

            exit_price = None
            exit_reason = None
            stop = position['stop']
            tp = position['tp']
            kf = position['kinetic_floor']

            if side == 1:
                # 多头
                if cfg.exit_mode == 'kinetic_trail':
                    # 跌破动能底线出场
                    if lows[i] < kf:
                        exit_price = kf
                        exit_reason = 'kinetic'
                else:
                    if lows[i] <= stop:
                        exit_price = stop
                        exit_reason = 'stop'
                    elif np.isfinite(tp) and highs[i] >= tp:
                        exit_price = tp
                        exit_reason = 'tp'
                    # kinetic_atr: 额外检查动能底线
                    if exit_price is None and cfg.exit_mode == 'kinetic_atr':
                        if lows[i] < kf and kf > stop:
                            exit_price = kf
                            exit_reason = 'kinetic'
            else:
                # 空头
                if cfg.exit_mode == 'kinetic_trail':
                    if highs[i] > kf:
                        exit_price = kf
                        exit_reason = 'kinetic'
                else:
                    if highs[i] >= stop:
                        exit_price = stop
                        exit_reason = 'stop'
                    elif np.isfinite(tp) and lows[i] <= tp:
                        exit_price = tp
                        exit_reason = 'tp'
                    if exit_price is None and cfg.exit_mode == 'kinetic_atr':
                        if highs[i] > kf and kf < stop:
                            exit_price = kf
                            exit_reason = 'kinetic'

            if exit_price is not None:
                exit_cost = apply_cost(exit_price, side, risk_cfg, is_entry=False)
                if side == 1:
                    pnl_pct = (exit_cost - position['entry_cost']) / position['entry_cost']
                else:
                    pnl_pct = (position['entry_cost'] - exit_cost) / position['entry_cost']
                trades.append({
                    'entry_bar': position['entry_bar'],
                    'exit_bar': i,
                    'side': side,
                    'entry_price': position['entry_price'],
                    'exit_price': exit_price,
                    'entry_cost': position['entry_cost'],
                    'exit_cost': exit_cost,
                    'pnl_pct': pnl_pct,
                    'reason': exit_reason,
                })
                equity *= (1 + pnl_pct * cfg.position_pct)
                position = None

        # 3. 新信号(收盘挂单, 下一根开盘成交) - 仅当无持仓无挂单时
        if position is None and pending is None and signals[i] != 0:
            pending = (i, int(signals[i]))

        equity_curve[i] = equity

    # 强制平仓
    if position is not None:
        i = n - 1
        exit_price = closes[i]
        exit_cost = apply_cost(exit_price, position['side'], risk_cfg, is_entry=False)
        if position['side'] == 1:
            pnl_pct = (exit_cost - position['entry_cost']) / position['entry_cost']
        else:
            pnl_pct = (position['entry_cost'] - exit_cost) / position['entry_cost']
        trades.append({
            'entry_bar': position['entry_bar'],
            'exit_bar': i,
            'side': position['side'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'entry_cost': position['entry_cost'],
            'exit_cost': exit_cost,
            'pnl_pct': pnl_pct,
            'reason': 'force_close',
        })
        equity *= (1 + pnl_pct * cfg.position_pct)
        equity_curve[i] = equity

    # 统计
    total_return = (equity / cfg.initial_capital - 1) * 100
    n_trades = len(trades)
    wins = sum(1 for t in trades if t['pnl_pct'] > 0)
    win_rate = wins / max(1, n_trades) * 100

    # Sharpe (per-bar, 年化)
    if n > 1:
        rets = np.diff(equity_curve) / np.maximum(equity_curve[:-1], 1e-9)
        std = rets.std()
        if std > 0:
            sharpe = rets.mean() / std * np.sqrt(cfg.bars_per_year)
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    # 最大回撤
    peak = np.maximum.accumulate(equity_curve)
    dd = (equity_curve - peak) / np.maximum(peak, 1e-9)
    max_dd = float(dd.min() * 100)

    return {
        'total_return_pct': float(total_return),
        'sharpe': float(sharpe),
        'n_trades': n_trades,
        'win_rate': float(win_rate),
        'max_dd_pct': max_dd,
        'trades': trades,
        'equity_curve': equity_curve,
        'final_equity': float(equity),
    }
