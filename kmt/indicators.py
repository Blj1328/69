"""KMT indicators: spec-compliant zero-axis pattern, exhaustion, concordance.

Spec compliance (per system prompt):
- KineticConfig carries ema_period=52, price_dev_threshold=0.025,
  dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5, macd_turn_window=3,
  tf_concordance_need, tf_concordance_intervals=("1d",), exh_window=8
- zero_axis_pattern implements 4 conditions:
  1) price close to EMA52 (price_dev < 0.025)
  2) DIF near zero with dynamic threshold = max(0.0015*price, 0.5*ATR)
  3) MACD HIST sign flip within last 3 bars (neg->pos for long, pos->neg for short)
  4) multi-timeframe concordance (only closed higher-TF bars before main bar open)
- calibrate_thresholds: in-sample 25th pct of price_dev, 20th pct of dif_norm
- compute_all emits: price_dev, dif_norm, atr, adx, vol_confirm,
                    exh_long, exh_short, zero_long, zero_short
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Tuple
import numpy as np
import pandas as pd


# ----------------------------- low-level helpers ---------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0  # MACD bar (= 2 * (DIF - DEA)) per Chinese convention
    return dif, dea, hist


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    tr = pd.concat(
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_ = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_
    minus_di = 100 * minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


# ----------------------------- zero-axis pattern ---------------------------

def zero_axis_pattern(
    df: pd.DataFrame,
    cfg,
    higher_tf: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Append zero_long / zero_short columns to df (copy).

    Conditions (long / short mirror):
      L1) |close - ema52| / ema52 < price_dev_threshold
      L2) |dif| < max(dif_zero_min_pct * close, dif_zero_atr_mult * atr)
      L3) hist sign flip within last macd_turn_window bars:
          long: hist[i-2]<0 and hist[i-1]>0 (neg->pos) within window
          short: hist[i-2]>0 and hist[i-1]<0 (pos->neg) within window
      L4) multi-timeframe concordance (only higher-TF bars whose close_time <=
          current main bar open_time, i.e. already-closed higher-TF bars)
    """
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]

    ema52 = ema(close, cfg.ema_period)
    dif, dea, hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr_ = atr(high, low, close, cfg.atr_period)

    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif_norm = dif.abs() / close.replace(0, np.nan)

    out["price_dev"] = price_dev
    out["dif_norm"] = dif_norm
    out["atr"] = atr_

    # L1
    cond1 = price_dev < cfg.price_dev_threshold

    # L2 dynamic threshold
    dyn_thresh = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr_)
    cond2 = dif.abs() < dyn_thresh

    # L3 hist sign flip within last `macd_turn_window` bars
    # long: at least one neg->pos flip in window (last `window` HIST values)
    # short: at least one pos->neg flip in window
    w = max(2, cfg.macd_turn_window)
    hist_sign = np.sign(hist.values)
    n = len(hist)
    flip_long = np.zeros(n, dtype=bool)
    flip_short = np.zeros(n, dtype=bool)
    # pre-compute transitions
    for i in range(w, n):
        # consider last w bars (indices i-w+1 .. i)
        seg = hist_sign[i - w + 1: i + 1]
        # neg -> pos
        for k in range(1, len(seg)):
            if seg[k - 1] < 0 and seg[k] > 0:
                flip_long[i] = True
                break
        for k in range(1, len(seg)):
            if seg[k - 1] > 0 and seg[k] < 0:
                flip_short[i] = True
                break

    cond3_long = flip_long
    cond3_short = flip_short

    # L4 concordance: only use higher-TF bars whose close_time <= main bar open_time
    if cfg.tf_concordance_need and higher_tf is not None and len(higher_tf) > 0:
        # Build per-main-bar "trend vote" from last closed higher-TF bar
        ht = higher_tf.copy()
        if "close_time" not in ht.columns:
            # close_time in ms
            ht["close_time"] = ht.index.values.astype("int64") // 10**6
        ht_close_ms = ht["close_time"].values.astype("int64")
        ht_close = ht["close"].values
        ht_ema52 = ema(ht["close"], cfg.ema_period).values

        # main bar open_time in ms
        if "open_time" in out.columns:
            main_open_ms = out["open_time"].values.astype("int64")
        else:
            main_open_ms = out.index.values.astype("int64") // 10**6

        # for each main bar, find last higher-TF bar with close_time <= main_open
        idx = np.searchsorted(ht_close_ms, main_open_ms, side="right") - 1
        concord_up = np.zeros(n, dtype=bool)   # higher-TF bullish
        concord_dn = np.zeros(n, dtype=bool)   # higher-TF bearish
        valid = idx >= 0
        for i in np.where(valid)[0]:
            j = idx[i]
            if ht_close[j] > ht_ema52[j]:
                concord_up[i] = True
            elif ht_close[j] < ht_ema52[j]:
                concord_dn[i] = True
        cond4_long = concord_up
        cond4_short = concord_dn
    else:
        cond4_long = np.ones(n, dtype=bool)
        cond4_short = np.ones(n, dtype=bool)

    out["zero_long"] = cond1 & cond2 & cond3_long & cond4_long
    out["zero_short"] = cond1 & cond2 & cond3_short & cond4_short
    return out


# ----------------------------- exhaustion pattern --------------------------

def exhaustion_pattern(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """0-bar exhaustion: detect local extremes over exh_window bars."""
    out = df.copy() if "exh_long" not in df.columns else df
    w = cfg.exh_window
    low = out["low"]
    high = out["high"]
    # long exhaustion: current low is lowest in window -> downward momentum exhausted
    rolling_min = low.rolling(w, min_periods=1).min()
    rolling_max = high.rolling(w, min_periods=1).max()
    out["exh_long"] = low <= rolling_min
    out["exh_short"] = high >= rolling_max
    return out


# ----------------------------- calibration ---------------------------------

def calibrate_thresholds(df: pd.DataFrame, cfg) -> Tuple[float, float]:
    """In-sample calibration: 25th pct of price_dev, 20th pct of dif_norm."""
    pd_col = df.get("price_dev")
    dn_col = df.get("dif_norm")
    if pd_col is None or dn_col is None:
        return cfg.price_dev_threshold, cfg.dif_zero_min_pct
    pd_val = float(np.nanpercentile(pd_col.dropna(), 25))
    dn_val = float(np.nanpercentile(dn_col.dropna(), 20))
    cfg.calib_price_dev = pd_val
    cfg.calib_dif_norm = dn_val
    # apply calibration only if it tightens the trigger (smaller threshold)
    cfg.price_dev_threshold = min(cfg.price_dev_threshold, max(pd_val, 0.005))
    cfg.dif_zero_min_pct = min(cfg.dif_zero_min_pct, max(dn_val, 0.0005))
    return pd_val, dn_val


# ----------------------------- compute_all ---------------------------------

def compute_all(
    df: pd.DataFrame,
    cfg,
    higher_tf: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute every indicator needed by signals/backtest."""
    out = zero_axis_pattern(df, cfg, higher_tf=higher_tf)
    out = exhaustion_pattern(out, cfg)

    # ADX trend strength
    out["adx"] = adx(out["high"], out["low"], out["close"], cfg.adx_period)

    # Volume confirmation
    vol_mean = out["volume"].rolling(cfg.vol_confirm_window, min_periods=1).mean()
    out["vol_confirm"] = out["volume"] > cfg.vol_confirm_mult * vol_mean

    # always keep these spec columns present
    for col in ("price_dev", "dif_norm", "atr", "adx", "vol_confirm", "exh_long", "exh_short"):
        if col not in out.columns:
            out[col] = np.nan
    return out
