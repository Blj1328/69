"""Signal generation.

Signal chains (using zero_axis_pattern that includes concordance):
- strict  = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
- lenient = 归零轴 ∧ 共振

Concordance uses np.searchsorted on the higher-timeframe bar's close_time aligned
to the main bar's open_time -> only uses higher-TF bars that closed before the main
bar opened (no lookahead).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .indicators import (
    KineticConfig,
    compute_all,
    compute_atr,
    compute_macd,
    compute_kinetic_baseline,
    ema,
    macd_turn_signals,
)


@dataclass
class SignalConfig:
    use_lenient: bool = True
    require_vol_strict: bool = True
    require_exh_strict: bool = True
    tf_recent_zero_window: int = 5


def _concordance_aligned(main_df: pd.DataFrame, tf_df: pd.DataFrame):
    """Return indices in tf_df of the most-recent tf bar whose close_time <= main open_time.

    Uses np.searchsorted on tf_df['close_time'] (sorted ascending).
    Bars where no tf bar has closed yet get valid=False.
    """
    tf_ct = pd.to_datetime(tf_df["close_time"]).values.astype(np.int64)  # ns since epoch
    main_ot = pd.to_datetime(main_df["open_time"]).values.astype(np.int64)
    idx = np.searchsorted(tf_ct, main_ot, side="right") - 1
    valid = idx >= 0
    idx_clipped = np.clip(idx, 0, len(tf_ct) - 1)
    return idx_clipped, valid


def compute_tf_concordance(main_df: pd.DataFrame, tf_df: pd.DataFrame, cfg: KineticConfig,
                            sig_cfg: SignalConfig):
    """Compute boolean (conc_long, conc_short) aligned to main_df.index.

    Concordance is met when EITHER the higher-TF shows zero-axis conditions recently
    OR the higher-TF DIF slope is in the same direction over last 3 bars:
      - long  : DIF rising  (or recently归零轴 long-ready)
      - short : DIF falling (or recently归零轴 short-ready)
    """
    tf = tf_df.copy()
    close = tf["close"]
    ema52 = ema(close, cfg.ema_period)
    price_dev = ((close - ema52) / ema52).abs()
    dif, dea, hist = compute_macd(tf, cfg)
    atr = compute_atr(tf, cfg.atr_period)
    thr = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr)
    tf_zero_base = (price_dev < cfg.price_dev_threshold) & (dif.abs() < thr)

    # turn signals on the higher TF
    tf_turn_up, tf_turn_down = macd_turn_signals(hist, cfg)

    tf_zero_long = (tf_zero_base & tf_turn_up).fillna(False)
    tf_zero_short = (tf_zero_base & tf_turn_down).fillna(False)

    # DIF slope (rising/falling) over last 3 bars on the higher TF
    dif_slope = dif.diff(3)
    tf_rising = (dif_slope > 0).fillna(False)
    tf_falling = (dif_slope < 0).fillna(False)

    w = sig_cfg.tf_recent_zero_window
    conc_long_tf = ((tf_zero_long.rolling(w, min_periods=1).sum() > 0) | tf_rising).fillna(False)
    conc_short_tf = ((tf_zero_short.rolling(w, min_periods=1).sum() > 0) | tf_falling).fillna(False)

    idx, valid = _concordance_aligned(main_df, tf)
    conc_long = pd.Series(conc_long_tf.values[idx], index=main_df.index).fillna(False) & pd.Series(valid, index=main_df.index)
    conc_short = pd.Series(conc_short_tf.values[idx], index=main_df.index).fillna(False) & pd.Series(valid, index=main_df.index)
    return conc_long, conc_short


def generate_signals(df: pd.DataFrame, cfg: KineticConfig, tf_df: Optional[pd.DataFrame] = None,
                     sig_cfg: Optional[SignalConfig] = None) -> pd.DataFrame:
    """Append signal/signal_lenient/signal_regime/signal_quality columns to df."""
    if sig_cfg is None:
        sig_cfg = SignalConfig()
    df = compute_all(df, cfg)
    df = compute_kinetic_baseline(df, lookback=3)

    if cfg.tf_concordance_need and tf_df is not None and len(tf_df) > 0:
        conc_long, conc_short = compute_tf_concordance(df, tf_df, cfg, sig_cfg)
    else:
        conc_long = pd.Series(True, index=df.index)
        conc_short = pd.Series(True, index=df.index)

    close = df["close"]
    price_dev = df["price_dev"]
    dif_abs = df["dif_norm"]
    atr = df["atr"]
    thr = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr)
    cond1 = (price_dev < cfg.price_dev_threshold).fillna(False)
    cond2 = (dif_abs < thr).fillna(False)

    turn_up, turn_down = macd_turn_signals(df["hist"], cfg)

    zero_axis_long = cond1 & cond2 & turn_up & conc_long
    zero_axis_short = cond1 & cond2 & turn_down & conc_short

    # Round 2: ADX trend filter — only emit signals when ADX > min_adx_filter.
    # Default 0 = disabled. Song Jianyi: "震荡市勿用"; ADX<25 widely unreliable.
    if cfg.min_adx_filter > 0:
        adx_ok = (df["adx"].fillna(0.0) > cfg.min_adx_filter).reset_index(drop=True)
        zero_axis_long = (zero_axis_long.reset_index(drop=True) & adx_ok).fillna(False)
        zero_axis_short = (zero_axis_short.reset_index(drop=True) & adx_ok).fillna(False)

    # 0号K线 exhaustion: recent (within exh_window) exhaustion in opposite direction.
    exh_short_recent = (df["exh_short"].rolling(cfg.exh_window, min_periods=1).sum() > 0).fillna(False)
    exh_long_recent = (df["exh_long"].rolling(cfg.exh_window, min_periods=1).sum() > 0).fillna(False)

    vol = df["vol_confirm"].fillna(False)

    strict_long = zero_axis_long & exh_short_recent & vol
    strict_short = zero_axis_short & exh_long_recent & vol
    lenient_long = zero_axis_long
    lenient_short = zero_axis_short

    signal_strict = np.where(strict_long.values, 1, np.where(strict_short.values, -1, 0))
    signal_lenient = np.where(lenient_long.values, 1, np.where(lenient_short.values, -1, 0))

    df["signal"] = signal_strict
    df["signal_lenient"] = signal_lenient

    # Regime classification: ADX > 25 -> "trend", otherwise "range".
    adx = df["adx"].fillna(0.0).values
    regime = np.where(adx > 25.0, "trend", "range")
    df["signal_regime"] = regime

    # Quality: composite of normalized ADX + vol strength + |hist|/atr ratio.
    adx_n = np.clip(adx / 50.0, 0.0, 1.0)
    vol_ratio = (df["volume"] / df["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)).fillna(1.0).clip(0.0, 3.0) / 3.0
    hist_strength = (np.abs(df["hist"]) / (atr.replace(0, np.nan))).replace([np.inf, -np.inf], 0).fillna(0).clip(0.0, 3.0) / 3.0
    df["signal_quality"] = 0.4 * adx_n + 0.3 * vol_ratio.values + 0.3 * hist_strength.values

    return df
