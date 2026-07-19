"""kmt.indicators: Song Jianyi K-line Kinetic Energy Theory indicators.

Spec-compliant implementation:
- KineticConfig with ema_period/price_dev_threshold/dif_zero_min_pct etc.
- zero_axis_pattern: 4 conditions (price near EMA52, DIF near zero, MACD turn, concordance)
- calibrate_thresholds: in-sample percentile calibration
- compute_all: produces price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict
import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    ema_period: int = 52
    price_dev_threshold: float = 0.025
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    macd_turn_window: int = 3
    tf_concordance_need: int = 1
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    exh_window: int = 8
    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # ATR / ADX
    atr_period: int = 14
    adx_period: int = 14
    # Volume
    vol_ma_period: int = 20
    vol_ratio_threshold: float = 1.2
    # Exhaustion (0号K线)
    exh_dev_threshold: float = 0.05
    # Kinetic floor (0号K线 → 3号K线 lookback). Theory uses 3 on daily; on 4h use 18 (3 days).
    kinetic_floor_lookback: int = 3


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = (dif - dea) * 2  # standard MACD histogram × 2
    return dif, dea, hist


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    atr = compute_atr(high, low, close, period)
    atr_safe = atr.replace(0, np.nan)
    plus_di = 100 * (plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_safe)
    minus_di = 100 * (minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_safe)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx


def _concordance_align(main_df: pd.DataFrame, higher_df: pd.DataFrame, cfg: KineticConfig) -> pd.Series:
    """Align higher TF bars to main TF using close_time searchsorted.
    Only uses higher TF bars whose close_time <= main bar's open_time (no lookahead).
    Returns series of higher-TF trend (+1 up, -1 down) aligned to main_df.index.
    """
    if higher_df is None or len(higher_df) == 0:
        return pd.Series(0, index=main_df.index, dtype=int)
    if 'ema52' not in higher_df.columns:
        # compute on the fly
        h_close = higher_df['close']
        h_ema = compute_ema(h_close, cfg.ema_period)
    else:
        h_ema = higher_df['ema52']
    h_close_arr = higher_df['close'].values
    h_ema_arr = h_ema.values
    # Force both to nanoseconds for consistent comparison (handles ms vs ns dtype mismatch)
    h_ctime = higher_df['close_time'].values.astype('datetime64[ns]').view('int64')
    main_open = pd.DatetimeIndex(main_df.index).values.astype('datetime64[ns]').view('int64')
    # idx[i] = largest j such that h_ctime[j] <= main_open[i]
    idx = np.searchsorted(h_ctime, main_open, side='right') - 1
    idx = np.clip(idx, 0, len(higher_df) - 1)
    # Before any higher bar closed → trend unknown (0)
    valid = idx >= 0
    valid = valid & (h_ctime[np.clip(idx, 0, len(higher_df) - 1)] <= main_open)
    h_trend = np.where(h_close_arr[idx] > h_ema_arr[idx], 1,
                       np.where(h_close_arr[idx] < h_ema_arr[idx], -1, 0))
    h_trend = np.where(valid, h_trend, 0)
    return pd.Series(h_trend, index=main_df.index, dtype=int)


def compute_concordance(main_df: pd.DataFrame, higher_dfs: Dict[str, pd.DataFrame],
                        cfg: KineticConfig):
    """Compute concordance_long / concordance_short series aligned to main_df.
    Returns (concordance_long, concordance_short, trend).
    trend = combined higher-TF direction (+1 all up, -1 all down, 0 mixed/unknown).
    """
    n = len(main_df)
    if not higher_dfs:
        ones = pd.Series(True, index=main_df.index)
        trend = pd.Series(0, index=main_df.index, dtype=int)
        return ones, ones, trend
    aligned_trends = []
    for tf, h_df in higher_dfs.items():
        aligned_trends.append(_concordance_align(main_df, h_df, cfg).values)
    # stack
    stack = np.vstack(aligned_trends)  # shape (num_tfs, n)
    # all up → +1; all down → -1; else 0
    all_up = np.all(stack > 0, axis=0)
    all_down = np.all(stack < 0, axis=0)
    trend = np.where(all_up, 1, np.where(all_down, -1, 0))
    concordance_long = pd.Series(all_up, index=main_df.index)
    concordance_short = pd.Series(all_down, index=main_df.index)
    return concordance_long, concordance_short, pd.Series(trend, index=main_df.index, dtype=int)


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig,
                      concordance_long: Optional[pd.Series] = None,
                      concordance_short: Optional[pd.Series] = None):
    """4 conditions for zero-axis pattern (归零轴):
    1. price close to EMA52 (dev < price_dev_threshold)
    2. DIF near zero (|DIF| < max(dif_zero_min_pct*price, dif_zero_atr_mult*ATR))
    3. MACD HIST sign change in last macd_turn_window bars
    4. concordance (multilevel resonance)

    Returns (zero_axis, zero_axis_long, zero_axis_short, price_dev, dif_norm, atr).
    Direction (long/short) comes from HIST sign-change direction.
    """
    close = df['close']
    ema52 = compute_ema(close, cfg.ema_period)
    atr = compute_atr(df['high'], df['low'], close, cfg.atr_period)
    dif, dea, hist = compute_macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    cond1 = price_dev < cfg.price_dev_threshold

    dyn_thresh = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr)
    cond2 = dif.abs() < dyn_thresh

    hist_sign = np.sign(hist)
    hist_prev = hist_sign.shift(1)
    turned_pos = (hist_sign > 0) & (hist_prev <= 0) & (hist_prev != 0)  # neg→pos
    turned_neg = (hist_sign < 0) & (hist_prev >= 0) & (hist_prev != 0)  # pos→neg
    sign_change = turned_pos | turned_neg
    # also count sign change within last macd_turn_window bars
    for w in range(2, cfg.macd_turn_window + 1):
        prev_w = hist_sign.shift(w)
        change_pos = (hist_sign > 0) & (prev_w <= 0) & (prev_w != 0)
        change_neg = (hist_sign < 0) & (prev_w >= 0) & (prev_w != 0)
        turned_pos = turned_pos | change_pos
        turned_neg = turned_neg | change_neg
    cond3 = sign_change | turned_pos | turned_neg

    dif_norm = dif.abs() / close.replace(0, np.nan)

    if concordance_long is None:
        concordance_long = pd.Series(True, index=df.index)
    if concordance_short is None:
        concordance_short = pd.Series(True, index=df.index)

    zero_axis_long = cond1 & cond2 & turned_pos & concordance_long
    zero_axis_short = cond1 & cond2 & turned_neg & concordance_short
    zero_axis = zero_axis_long | zero_axis_short

    return zero_axis, zero_axis_long, zero_axis_short, price_dev, dif_norm, atr


def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                         price_dev_quantile: float = 0.25,
                         dif_norm_quantile: float = 0.20) -> KineticConfig:
    """Calibrate price_dev_threshold and dif_zero_min_pct on in-sample data."""
    close = df['close']
    ema52 = compute_ema(close, cfg.ema_period)
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif, _, _ = compute_macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    dif_norm = dif.abs() / close.replace(0, np.nan)

    pd_q = float(price_dev.quantile(price_dev_quantile))
    dn_q = float(dif_norm.quantile(dif_norm_quantile))

    new_cfg = KineticConfig(**{**cfg.__dict__})
    new_cfg.price_dev_threshold = float(np.clip(pd_q, 0.005, 0.05))
    new_cfg.dif_zero_min_pct = float(np.clip(dn_q, 0.0005, 0.005))
    return new_cfg


def compute_exhaustion(df: pd.DataFrame, cfg: KineticConfig):
    """0号K线 exhaustion: price far from EMA52 (dev > exh_dev_threshold) + volume spike.
    exh_long: oversold (price below EMA52, dev large, vol confirm) → reversal up
    exh_short: overbought (price above EMA52, dev large, vol confirm) → reversal down
    """
    close = df['close']
    ema52 = compute_ema(close, cfg.ema_period)
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    vol_ma = df['volume'].rolling(cfg.vol_ma_period).mean()
    vol_ratio = df['volume'] / vol_ma.replace(0, np.nan)
    vol_confirm = vol_ratio >= cfg.vol_ratio_threshold
    exh_long = (close < ema52) & (price_dev > cfg.exh_dev_threshold) & vol_confirm
    exh_short = (close > ema52) & (price_dev > cfg.exh_dev_threshold) & vol_confirm
    return exh_long, exh_short, vol_confirm


def compute_kinetic_floor(df: pd.DataFrame, cfg: KineticConfig, lookback: int = None):
    """Theory-accurate 动能底线 (kinetic floor) from Song Jianyi's 0号K线 pattern.

    Long floor: when a 0号K线 forms (high[i] < high[i-1] while still in uptrend
                close > ema52), floor = low[i-lookback]. Floor ratchets UPWARD only
                (updates only when a new 0号K线 yields a higher floor) → preserves inertia.
    Short ceiling: when low[i] > low[i-1] while close < ema52, ceiling = high[i-lookback].
                Ratchets DOWNWARD only.

    This differs from ATR trailing stops: the floor only moves when a new 0号K线
    pattern forms (rare), giving it the inertia that kinetic_atr was found to destroy.

    Returns (long_floor, short_ceiling) as pd.Series aligned to df.index.
    """
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    close = df['close'].values.astype(float)
    ema52 = df['ema52'].values.astype(float) if 'ema52' in df.columns else None
    n = len(df)
    if lookback is None:
        lookback = cfg.kinetic_floor_lookback

    long_floor = np.full(n, np.nan)
    short_ceiling = np.full(n, np.nan)
    cur_long = np.nan
    cur_short = np.nan

    for i in range(n):
        if i >= lookback and i >= 1 and ema52 is not None and not np.isnan(ema52[i]):
            # Long 0号K线: high fails to make new high while still in uptrend (close > ema52)
            if high[i] < high[i - 1] and close[i] > ema52[i]:
                new_floor = low[i - lookback]
                # Floor must be BELOW current close (otherwise it's from a higher-price regime
                # during a drop, which would put the stop above market → instant exit)
                if (not np.isnan(new_floor)) and new_floor > 0 and new_floor < close[i]:
                    if np.isnan(cur_long) or new_floor > cur_long:
                        cur_long = new_floor
            # Short 0号K线: low fails to make new low while still in downtrend (close < ema52)
            if low[i] > low[i - 1] and close[i] < ema52[i]:
                new_ceiling = high[i - lookback]
                # Ceiling must be ABOVE current close
                if (not np.isnan(new_ceiling)) and new_ceiling > 0 and new_ceiling > close[i]:
                    if np.isnan(cur_short) or new_ceiling < cur_short:
                        cur_short = new_ceiling
        long_floor[i] = cur_long
        short_ceiling[i] = cur_short

    return (pd.Series(long_floor, index=df.index, name='kinetic_floor_long'),
            pd.Series(short_ceiling, index=df.index, name='kinetic_floor_short'))


def align_higher_floor(main_df: pd.DataFrame, higher_df: pd.DataFrame,
                       cfg: KineticConfig) -> tuple:
    """Align higher-TF kinetic floor to main TF using close_time searchsorted.
    Only uses higher-TF bars that have CLOSED BEFORE the main bar's open (no lookahead).
    Returns (long_floor_aligned, short_ceiling_aligned) as pd.Series on main_df.index.
    """
    if higher_df is None or len(higher_df) == 0:
        return (pd.Series(np.nan, index=main_df.index, name='kinetic_floor_long'),
                pd.Series(np.nan, index=main_df.index, name='kinetic_floor_short'))
    if 'kinetic_floor_long' not in higher_df.columns or 'ema52' not in higher_df.columns:
        # compute on the fly on higher df
        higher_df = compute_all(higher_df, cfg)
    # Always recompute the higher-TF floor with lookback=3 (theory's daily-chart lookback),
    # regardless of the main TF's config lookback. This ensures the 1d floor = 3-day low.
    if 'ema52' in higher_df.columns:
        kf_l, kf_s = compute_kinetic_floor(higher_df, cfg, lookback=3)
        h_kf_long = kf_l.values.astype(float)
        h_kf_short = kf_s.values.astype(float)
    else:
        h_kf_long = higher_df['kinetic_floor_long'].values.astype(float)
        h_kf_short = higher_df['kinetic_floor_short'].values.astype(float)
    # Force both to nanoseconds for consistent comparison (handles ms vs ns dtype mismatch)
    h_ctime = higher_df['close_time'].values.astype('datetime64[ns]').view('int64')
    main_open = pd.DatetimeIndex(main_df.index).values.astype('datetime64[ns]').view('int64')
    idx = np.searchsorted(h_ctime, main_open, side='right') - 1
    idx = np.clip(idx, 0, len(higher_df) - 1)
    valid = idx >= 0
    # Also invalidate when the higher bar's close_time is AFTER main bar's open (lookahead)
    valid = valid & (h_ctime[np.clip(idx, 0, len(higher_df) - 1)] <= main_open)
    long_aligned = np.where(valid, h_kf_long[idx], np.nan)
    short_aligned = np.where(valid, h_kf_short[idx], np.nan)
    return (pd.Series(long_aligned, index=main_df.index, name='kinetic_floor_long'),
            pd.Series(short_aligned, index=main_df.index, name='kinetic_floor_short'))


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Compute all indicators. Produces columns:
    price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short
    plus ema52, dif, dea, hist (helpers).
    """
    df = df.copy()
    close = df['close']
    ema52 = compute_ema(close, cfg.ema_period)
    atr = compute_atr(df['high'], df['low'], close, cfg.atr_period)
    dif, dea, hist = compute_macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    adx = compute_adx(df['high'], df['low'], close, cfg.adx_period)
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif_norm = dif.abs() / close.replace(0, np.nan)
    exh_long, exh_short, vol_confirm = compute_exhaustion(df, cfg)

    # Assign ema52 to df BEFORE compute_kinetic_floor (which reads df['ema52'])
    df['ema52'] = ema52
    kf_long, kf_short = compute_kinetic_floor(df, cfg)

    df['atr'] = atr
    df['dif'] = dif
    df['dea'] = dea
    df['hist'] = hist
    df['adx'] = adx
    df['price_dev'] = price_dev
    df['dif_norm'] = dif_norm
    df['vol_confirm'] = vol_confirm
    df['exh_long'] = exh_long
    df['exh_short'] = exh_short
    df['kinetic_floor_long'] = kf_long
    df['kinetic_floor_short'] = kf_short
    return df
