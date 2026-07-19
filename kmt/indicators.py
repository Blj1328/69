"""Indicators for Song Jianyi K-line kinetic theory.

Spec-compliant KineticConfig + zero_axis_pattern (4 conditions) + calibrate_thresholds
+ compute_all producing price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short.

zero_axis_pattern (4 conditions):
1) price deviation from EMA52 < price_dev_threshold (default 2.5%)
2) |DIF| near zero: |dif| < max(dif_zero_min_pct * price, dif_zero_atr_mult * ATR)
3) MACD HIST turn within last macd_turn_window bars (sign change - -> + or + -> -)
4) multi-timeframe concordance (computed in signals.py and passed in)
"""
from dataclasses import dataclass, field, asdict
from typing import Tuple, Optional

import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    # Spec-required params
    ema_period: int = 52
    price_dev_threshold: float = 0.025
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    macd_turn_window: int = 3
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    exh_window: int = 8
    # Round 2 hypothesis: ADX trend filter — Song Jianyi explicitly cautions
    # "震荡市勿用" 0号K线 strategy; ADX<25 widely documented as low-reliability
    # for trend signals. 0 = disabled (backward-compat).
    min_adx_filter: float = 0.0
    # Standard MACD/ATR/ADX params
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    adx_period: int = 14
    vol_ma_period: int = 20


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_macd(df: pd.DataFrame, cfg: KineticConfig):
    """Returns (dif, dea, hist) following Chinese MACD convention hist=(DIF-DEA)*2."""
    close = df["close"]
    fast = ema(close, cfg.macd_fast)
    slow = ema(close, cfg.macd_slow)
    dif = fast - slow
    dea = ema(dif, cfg.macd_signal)
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    high = df["high"]; low = df["low"]; close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int) -> pd.Series:
    high = df["high"]; low = df["low"]; close = df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = compute_atr(df, period)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(span=period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(span=period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean()


def macd_turn_signals(hist: pd.Series, cfg: KineticConfig):
    """Return (turn_up, turn_down) boolean Series.
    turn_up  : hist changed from negative to positive within last macd_turn_window bars.
    turn_down: hist changed from positive to negative within last macd_turn_window bars.
    """
    sign_hist = np.sign(hist.fillna(0.0))
    turn_up = pd.Series(False, index=hist.index)
    turn_down = pd.Series(False, index=hist.index)
    for k in range(1, cfg.macd_turn_window + 1):
        prev = sign_hist.shift(k)
        up = (prev < 0) & (sign_hist > 0)
        dn = (prev > 0) & (sign_hist < 0)
        turn_up = turn_up | up.fillna(False)
        turn_down = turn_down | dn.fillna(False)
    return turn_up, turn_down


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig,
                      concordance_long: Optional[pd.Series] = None,
                      concordance_short: Optional[pd.Series] = None):
    """Compute zero-axis conditions.
    Returns (zero_axis_long, zero_axis_short, price_dev, dif_abs, atr).
    Concordance is provided externally (from signals.py) and AND-ed into the result.
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    price_dev = ((close - ema52) / ema52).abs()
    dif, dea, hist = compute_macd(df, cfg)
    atr = compute_atr(df, cfg.atr_period)
    dif_abs = dif.abs()

    thr = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr)
    cond1 = price_dev < cfg.price_dev_threshold
    cond2 = dif_abs < thr

    turn_up, turn_down = macd_turn_signals(hist, cfg)
    cond3_long = turn_up
    cond3_short = turn_down

    if concordance_long is None:
        concordance_long = pd.Series(True, index=df.index)
    if concordance_short is None:
        concordance_short = pd.Series(True, index=df.index)

    zero_axis_long = cond1 & cond2 & cond3_long & concordance_long
    zero_axis_short = cond1 & cond2 & cond3_short & concordance_short
    return zero_axis_long.fillna(False), zero_axis_short.fillna(False), price_dev, dif_abs, atr


def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                          price_dev_quantile: float = 0.25,
                          dif_norm_quantile: float = 0.20) -> KineticConfig:
    """Return a new KineticConfig with thresholds calibrated on in-sample data.
    - price_dev_threshold = 25th percentile of |close-ema52|/ema52
    - dif_zero_min_pct   = 20th percentile of |dif| / mean(price), clamped to a tiny floor.
    """
    new_cfg = KineticConfig(**asdict(cfg))
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    price_dev = ((close - ema52) / ema52).abs()
    dif, _, _ = compute_macd(df, cfg)
    dif_abs = dif.abs()

    pd_arr = price_dev.dropna().values
    if len(pd_arr) > 0:
        thr = float(np.nanpercentile(pd_arr, int(round(price_dev_quantile * 100))))
        if thr > 0 and not np.isnan(thr):
            new_cfg.price_dev_threshold = min(max(thr, 1e-4), 0.10)

    dn_arr = dif_abs.dropna().values
    mean_price = float(close.mean())
    if len(dn_arr) > 0 and mean_price > 0:
        dthr = float(np.nanpercentile(dn_arr, int(round(dif_norm_quantile * 100))))
        if dthr > 0 and not np.isnan(dthr):
            new_cfg.dif_zero_min_pct = max(min(dthr / mean_price, 0.05), 1e-6)
    return new_cfg


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Compute every indicator column used downstream.
    Adds: ema52, dif, dea, hist, price_dev, dif_norm, atr, adx, vol_confirm,
          exh_long, exh_short.
    """
    df = df.copy()
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    df["ema52"] = ema52
    df["price_dev"] = ((close - ema52) / ema52).abs()

    dif, dea, hist = compute_macd(df, cfg)
    df["dif"] = dif
    df["dea"] = dea
    df["hist"] = hist
    df["dif_norm"] = dif.abs()

    df["atr"] = compute_atr(df, cfg.atr_period)
    df["adx"] = compute_adx(df, cfg.adx_period)

    vol_ma = df["volume"].rolling(cfg.vol_ma_period, min_periods=1).mean()
    df["vol_confirm"] = (df["volume"] > vol_ma).fillna(False)

    # Exhaustion patterns over exh_window.
    # exh_long  : hist at local max within window AND positive -> buying exhaustion (trend peak).
    # exh_short : hist at local min within window AND negative -> selling exhaustion (trend trough).
    hist_arr = hist.values
    n = len(hist_arr)
    exh_long = np.zeros(n, dtype=bool)
    exh_short = np.zeros(n, dtype=bool)
    w = cfg.exh_window
    for i in range(n):
        lo = max(0, i - w)
        window = hist_arr[lo:i + 1]
        if np.any(np.isnan(window)):
            continue
        cur = hist_arr[i]
        if cur == window.max() and cur > 0:
            exh_long[i] = True
        if cur == window.min() and cur < 0:
            exh_short[i] = True
    df["exh_long"] = exh_long
    df["exh_short"] = exh_short
    return df


def compute_kinetic_baseline(df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """Mark 0号K线 patterns and the associated 3号K线 extremum (baseline candidate).

    Theory (consistent across multiple Song Jianyi sources):
    - 0号K线 (long context): in an uptrend, first K whose HIGH does NOT make a new high
      vs prior bar's high -> buying exhausted.
    - 0号K线 (short context): in a downtrend, first K whose LOW does NOT make a new low
      vs prior bar's low -> selling exhausted.
    - From the 0号K线, count back `lookback` bars (default 3) to the "3号K线".
      long_baseline  = 3号K线's LOW  (uptrend support, used as trailing stop for longs).
      short_baseline = 3号K线's HIGH (downtrend resistance, used as trailing stop for shorts).

    NOTE: This function does NOT ratchet. It only emits per-bar baseline candidates where
    a 0号K线 pattern fires. The trailing/ratchet is handled per-position in the backtest
    so that a baseline from a prior (broken) trend doesn't pollute a new position.

    Adds columns: zero_k_long, zero_k_short, kinetic_long_base, kinetic_short_base.
    """
    df = df.copy()
    n = len(df)
    highs = df["high"].values
    lows = df["low"].values

    zero_k_long = np.zeros(n, dtype=bool)
    zero_k_short = np.zeros(n, dtype=bool)
    long_base = np.full(n, np.nan)
    short_base = np.full(n, np.nan)

    for i in range(1, n):
        if i >= lookback:
            if highs[i] < highs[i - 1]:
                zero_k_long[i] = True
                long_base[i] = float(lows[i - lookback])
            if lows[i] > lows[i - 1]:
                zero_k_short[i] = True
                short_base[i] = float(highs[i - lookback])

    df["zero_k_long"] = zero_k_long
    df["zero_k_short"] = zero_k_short
    df["kinetic_long_base"] = long_base
    df["kinetic_short_base"] = short_base
    return df
