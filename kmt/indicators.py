"""Kinetic Theory indicators: zero-axis pattern, exhaustion, concordance.

Spec-compliant implementation of Song Jianyi K-line Kinetic Theory:
- KineticConfig with ema_period=52, price_dev_threshold=0.025,
  dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5, macd_turn_window=3,
  tf_concordance_need, tf_concordance_intervals=("1d",), exh_window=8.
- zero_axis_pattern: 4 conditions
  1) price close to EMA52 (dev < threshold)
  2) DIF near zero (dynamic threshold = max(0.15%*price, 0.5*ATR))
  3) MACD HIST turn within last 3 bars (negative->positive or positive->negative)
  4) multi-timeframe concordance
- calibrate_thresholds: in-sample price_dev 25th pct, dif_norm 20th pct
- compute_all: produces price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    # EMA / MACD core
    ema_period: int = 52
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Zero-axis pattern thresholds (spec)
    price_dev_threshold: float = 0.025        # price vs EMA52 deviation cap
    dif_zero_min_pct: float = 0.0015          # 0.15% of price floor for DIF zero band
    dif_zero_atr_mult: float = 0.5            # 0.5 * ATR floor for DIF zero band
    macd_turn_window: int = 3                 # HIST sign flip within last N bars

    # Multi-timeframe concordance
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)

    # Exhaustion window for 0-bar exhaustion pattern
    exh_window: int = 8

    # ADX trend strength
    adx_period: int = 14
    adx_threshold: float = 20.0

    # Volume confirmation
    vol_ma_period: int = 20
    vol_ratio_threshold: float = 1.0

    # ATR
    atr_period: int = 14

    # Calibrated thresholds (filled by calibrate_thresholds); None => use static.
    calibrated_price_dev: float | None = None
    calibrated_dif_norm: float | None = None


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False, min_periods=period).mean()


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    plus_dm = (high.diff()).where((high.diff() > -low.diff()) & (high.diff() > 0), 0.0)
    minus_dm = (-low.diff()).where((-low.diff() > high.diff()) & (-low.diff() > 0), 0.0)
    tr = pd.concat(
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=period, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False, min_periods=period).mean()


def _macd(close: pd.Series, fast: int, slow: int, signal: int) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    dif = ema_fast - ema_slow
    dea = _ema(dif, signal)
    hist = (dif - dea) * 2.0
    return dif, dea, hist


# ---------------------------------------------------------------------------
# Zero-axis pattern (4 conditions)
# ---------------------------------------------------------------------------

def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig, higher_tf_data: dict | None = None) -> pd.Series:
    """Return boolean Series: True where all 4 zero-axis conditions hold.

    Conditions:
      1) |close - EMA52| / close < price_dev_threshold (price close to EMA52)
      2) |DIF| <= max(dif_zero_min_pct * close, dif_zero_atr_mult * ATR)
      3) MACD HIST sign flip within the last macd_turn_window bars
      4) Multi-timeframe concordance (higher TF trend aligned with the
         candidate direction inferred from HIST sign change)
    """
    close = df["close"]
    ema = _ema(close, cfg.ema_period)
    atr = _atr(df, cfg.atr_period)
    dif, _dea, hist = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    # Condition 1: price dev
    price_dev = (close - ema).abs() / close
    pd_thr = (
        cfg.calibrated_price_dev
        if cfg.calibrated_price_dev is not None
        else cfg.price_dev_threshold
    )
    cond1 = price_dev < pd_thr

    # Condition 2: DIF near zero with dynamic threshold
    dif_zero_band = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr)
    cond2 = dif.abs() <= dif_zero_band

    # Condition 3: MACD HIST sign flip within the last macd_turn_window bars
    # We detect a flip at bar i if hist[i]*hist[i-k] < 0 for some k in [1..window]
    # and hist[i] != 0. Direction is sign(hist[i]).
    sign_hist = np.sign(hist.values)
    n = len(sign_hist)
    flip = np.zeros(n, dtype=bool)
    flip_dir = np.zeros(n, dtype=int)  # +1 means neg->pos (long), -1 pos->neg (short)
    w = cfg.macd_turn_window
    for i in range(w, n):
        si = sign_hist[i]
        if si == 0:
            continue
        for k in range(1, w + 1):
            sp = sign_hist[i - k]
            if sp == 0:
                continue
            if si * sp < 0:
                flip[i] = True
                flip_dir[i] = int(si)
                break
    cond3 = pd.Series(flip, index=df.index)

    # Condition 4: multi-timeframe concordance
    if cfg.tf_concordance_need and higher_tf_data:
        cond4 = _concordance_aligned(df, higher_tf_data, pd.Series(flip_dir, index=df.index))
    else:
        cond4 = pd.Series(True, index=df.index)

    return cond1 & cond2 & cond3 & cond4


def _concordance_aligned(main_df: pd.DataFrame, higher_tf: dict, flip_dir: pd.Series) -> pd.Series:
    """For each main bar, look up the most recent higher-TF bar whose
    close_time <= main bar OPEN time (i.e. already closed before main bar opens).
    This prevents look-ahead bias.

    `higher_tf` is a dict like {"1d": DataFrame} with columns close_time, close, ema52.
    """
    out = pd.Series(True, index=main_df.index)
    main_open_time = main_df["open_time"].values
    for tf, tf_df in higher_tf.items():
        if tf_df is None or len(tf_df) == 0:
            continue
        tf_close_time = tf_df["close_time"].values
        tf_ema = tf_df["ema52"].values
        tf_close = tf_df["close"].values
        # For each main bar open time, find index of last tf bar with close_time <= open_time
        idx = np.searchsorted(tf_close_time, main_open_time, side="right") - 1
        aligned_trend = np.full(len(main_df), 0, dtype=int)
        for i, j in enumerate(idx):
            if j >= 0:
                aligned_trend[i] = 1 if tf_close[j] > tf_ema[j] else (-1 if tf_close[j] < tf_ema[j] else 0)
        # Concordance: higher TF trend must match flip_dir (or be neutral)
        aligned_series = pd.Series(aligned_trend, index=main_df.index)
        out = out & ((aligned_series == 0) | (aligned_series == flip_dir))
    return out


# ---------------------------------------------------------------------------
# Exhaustion (0-bar) pattern
# ---------------------------------------------------------------------------

def _exhaustion(df: pd.DataFrame, window: int) -> Tuple[pd.Series, pd.Series]:
    """Return (exh_long, exh_short) boolean Series.

    exh_long: recent `window` low made a new low but close recovered above
      previous bar's midpoint, with bullish reversal candle.
    exh_short: symmetric (new high then bearish reversal).
    Simplified spec: extreme position in window + reversal candle.
    """
    high, low, close = df["high"], df["low"], df["close"]
    roll_min = low.rolling(window).min()
    roll_max = high.rolling(window).max()
    mid = (high + low) / 2.0
    # bullish reversal: this bar's low touches roll_min and close > mid
    exh_long = (low <= roll_min) & (close > mid.shift(1))
    exh_short = (high >= roll_max) & (close < mid.shift(1))
    return exh_long, exh_short


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """Compute in-sample price_dev 25th percentile and dif_norm 20th percentile
    and store on the config (returns a new config copy).
    """
    close = df["close"]
    ema = _ema(close, cfg.ema_period)
    atr = _atr(df, cfg.atr_period)
    dif, _dea, _hist = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    price_dev = ((close - ema).abs() / close).dropna()
    dif_norm = (dif.abs() / close).replace([np.inf, -np.inf], np.nan).dropna()

    new_cfg = KineticConfig(**{**cfg.__dict__})
    if len(price_dev) > 0:
        new_cfg.calibrated_price_dev = float(np.nanpercentile(price_dev.values, 25))
    if len(dif_norm) > 0:
        new_cfg.calibrated_dif_norm = float(np.nanpercentile(dif_norm.values, 20))
    return new_cfg


# ---------------------------------------------------------------------------
# Real 0号/3号K线 kinetic bottom line (Song Jianyi theory, spec-compliant)
# ---------------------------------------------------------------------------

def kinetic_bottom_line_long(df: pd.DataFrame, window: int = 3) -> pd.Series:
    """For each bar i, return the LONG kinetic bottom line value.

    Theory (Song Jianyi):
      - In an uptrend, a bar whose HIGH does NOT make a new high (vs the
        recent uptrend) is the "0号K线".
      - Count back `window` bars (default 3); the bar at i-window is the "3号K线".
      - The LOW of that 3号K线 is the long kinetic bottom line candidate.
      - Ratchet upward (only moves favorably).

    Stricter condition (per theory article "前面三根一直往上冲，突然这根高点
    没有超过前面那根"): a 0号K线 candidate requires
      highs[i] < highs[i-1]  AND  highs[i-1] >= max(highs[i-3:i-1])
    i.e. the prior bar was itself a 3-bar new high, then this bar failed to
    exceed it. This avoids firing on every 1-bar pullback in a healthy uptrend.
    """
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    out = np.full(n, np.nan)
    current = np.nan
    for i in range(window + 1, n):
        # 0号K线 candidate: this bar's high < prior bar's high, AND prior bar
        # was itself making a new high vs the 3 bars before it.
        if highs[i] < highs[i - 1] and highs[i - 1] >= max(highs[i - 3:i - 1]):
            three_idx = i - window
            cand = lows[three_idx]
            if np.isfinite(cand):
                if not np.isfinite(current) or cand > current:
                    current = cand
        out[i] = current
    return pd.Series(out, index=df.index, name="kinetic_bl_long")


def kinetic_bottom_line_short(df: pd.DataFrame, window: int = 3) -> pd.Series:
    """Symmetric short-side kinetic top line (HIGH of 3号K线, ratchets DOWNWARD).

    Stricter condition: lows[i] > lows[i-1] AND lows[i-1] <= min(lows[i-3:i-1]).
    """
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    out = np.full(n, np.nan)
    current = np.nan
    for i in range(window + 1, n):
        if lows[i] > lows[i - 1] and lows[i - 1] <= min(lows[i - 3:i - 1]):
            three_idx = i - window
            cand = highs[three_idx]
            if np.isfinite(cand):
                if not np.isfinite(current) or cand < current:
                    current = cand
        out[i] = current
    return pd.Series(out, index=df.index, name="kinetic_bl_short")


# ---------------------------------------------------------------------------
# compute_all
# ---------------------------------------------------------------------------

def compute_all(df: pd.DataFrame, cfg: KineticConfig, higher_tf_data: dict | None = None) -> pd.DataFrame:
    """Return a copy of df augmented with indicator columns."""
    out = df.copy()
    close = out["close"]
    ema = _ema(close, cfg.ema_period)
    atr = _atr(df, cfg.atr_period)
    adx = _adx(df, cfg.adx_period)
    dif, dea, hist = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    out["ema52"] = ema
    out["atr"] = atr
    out["adx"] = adx
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["price_dev"] = (close - ema).abs() / close
    out["dif_norm"] = (dif.abs() / close).replace([np.inf, -np.inf], np.nan)

    # Volume confirmation: current volume > MA(vol_ratio_threshold * vol_ma)
    vol_ma = out["volume"].rolling(cfg.vol_ma_period).mean()
    out["vol_confirm"] = out["volume"] > (cfg.vol_ratio_threshold * vol_ma)

    # Exhaustion patterns
    exh_long, exh_short = _exhaustion(df, cfg.exh_window)
    out["exh_long"] = exh_long
    out["exh_short"] = exh_short

    # Zero-axis pattern (4 conditions)
    out["zero_axis"] = zero_axis_pattern(out, cfg, higher_tf_data)

    # Real 0号/3号K线 kinetic bottom lines (Song Jianyi theory)
    out["kinetic_bl_long"] = kinetic_bottom_line_long(df, window=3)
    out["kinetic_bl_short"] = kinetic_bottom_line_short(df, window=3)

    return out
