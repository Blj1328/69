"""Signal generation: strict / lenient / regime / quality.

Spec:
  strict   = zero_axis ∧ 0-bar exhaustion ∧ volume ∧ concordance
  lenient  = zero_axis ∧ concordance (concordance already inside zero_axis)
  _concordance_aligned: uses close_time + np.searchsorted to align higher TF
                        bars (only those closed BEFORE main bar open) - no look-ahead
  Outputs: signal, signal_lenient, signal_regime, signal_quality
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import KineticConfig, zero_axis_pattern, _macd, _ema, _atr, _adx


def _hist_turn_direction(hist: pd.Series, window: int) -> pd.Series:
    """+1 where HIST just turned positive (neg->pos), -1 pos->neg, 0 otherwise."""
    sign_hist = np.sign(hist.values)
    n = len(sign_hist)
    out = np.zeros(n, dtype=int)
    for i in range(window, n):
        si = sign_hist[i]
        if si == 0:
            continue
        for k in range(1, window + 1):
            sp = sign_hist[i - k]
            if sp == 0:
                continue
            if si * sp < 0:
                out[i] = int(si)
                break
    return pd.Series(out, index=hist.index)


def generate(df: pd.DataFrame, cfg: KineticConfig, higher_tf_data: dict | None = None) -> pd.DataFrame:
    out = df.copy()

    # Zero-axis (already includes concordance via indicators.zero_axis_pattern)
    za = zero_axis_pattern(df, cfg, higher_tf_data)
    out["zero_axis"] = za

    # Direction from HIST turn (the same logic used inside zero_axis)
    _dif, _dea, hist = _macd(df["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    direction = _hist_turn_direction(hist, cfg.macd_turn_window)

    # Volume confirm
    vol_ma = df["volume"].rolling(cfg.vol_ma_period).mean()
    vol_confirm = df["volume"] > (cfg.vol_ratio_threshold * vol_ma)

    # 0-bar exhaustion
    high, low = df["high"], df["low"]
    roll_min = low.rolling(cfg.exh_window).min()
    roll_max = high.rolling(cfg.exh_window).max()
    mid = (high + low) / 2.0
    exh_long = (low <= roll_min) & (df["close"] > mid.shift(1))
    exh_short = (high >= roll_max) & (df["close"] < mid.shift(1))

    # --- signal_lenient = zero_axis ∧ concordance (concordance baked in zero_axis) ---
    long_lenient = za & (direction > 0)
    short_lenient = za & (direction < 0)
    sig_lenient = pd.Series(0, index=df.index, dtype=int)
    sig_lenient[long_lenient] = 1
    sig_lenient[short_lenient] = -1
    out["signal_lenient"] = sig_lenient

    # --- signal (strict) = zero_axis ∧ 0-bar exhaustion ∧ volume ∧ concordance ---
    long_strict = za & exh_long & vol_confirm & (direction > 0)
    short_strict = za & exh_short & vol_confirm & (direction < 0)
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[long_strict] = 1
    sig[short_strict] = -1
    out["signal"] = sig

    # --- regime: trend (ADX) classification ---
    adx = _adx(df, cfg.adx_period)
    out["signal_regime"] = pd.Series("range", index=df.index, dtype=object)
    out.loc[adx > cfg.adx_threshold, "signal_regime"] = "trend"

    # --- quality: simple composite score in [0,1] ---
    # Stronger when ADX large, vol_confirm True, |price_dev| small
    adx_norm = (adx / (cfg.adx_threshold * 2.0)).clip(0, 1).fillna(0)
    pd_norm = (1.0 - out.get("price_dev", pd.Series(0, index=df.index))).clip(0, 1).fillna(0)
    vol_bin = vol_confirm.astype(float).fillna(0.0)
    quality = (0.4 * adx_norm + 0.3 * pd_norm + 0.3 * vol_bin).clip(0, 1)
    out["signal_quality"] = quality

    return out
