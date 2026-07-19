"""KMT indicators: zero-axis pattern, exhaustion, concordance.

Spec-compliant implementation of Song Jianyi's K-line Kinetic Theory:
  - zero_axis_pattern: 4 conditions
      1) price close to EMA52 (deviation < price_dev_threshold)
      2) DIF approaches zero (dynamic threshold max(0.15%*price, 0.5*ATR))
      3) MACD HIST turning (last `macd_turn_window` HIST bars flip sign)
      4) multi-timeframe concordance (only closed larger-TF bars before main bar open)
  - calibrate_thresholds: in-sample price_dev 25th percentile / dif_norm 20th percentile
  - compute_all produces: price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    # EMA / MACD
    ema_period: int = 52
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # zero-axis pattern thresholds
    price_dev_threshold: float = 0.025   # |close-ema52|/ema52 < 2.5%
    dif_zero_min_pct: float = 0.0015     # 0.15% of price
    dif_zero_atr_mult: float = 0.5       # 0.5 * ATR
    macd_turn_window: int = 3            # last N HIST bars for turn detection
    # multi-timeframe concordance
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    # exhaustion
    exh_window: int = 8
    # ADX
    adx_period: int = 14
    # ATR
    atr_period: int = 14
    # calibrated thresholds (set by calibrate_thresholds)
    calib_price_dev: float = 0.025
    calib_dif_norm: float = 0.0015


# ------------------------------- EMA / MACD -------------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def compute_macd(close: pd.Series, cfg: KineticConfig) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return (dif, dea, hist) where dif=fast-slow, dea=signal, hist=2*(dif-dea)."""
    fast = ema(close, cfg.macd_fast)
    slow = ema(close, cfg.macd_slow)
    dif = fast - slow
    dea = ema(dif, cfg.macd_signal)
    hist = 2 * (dif - dea)
    return dif, dea, hist


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False, min_periods=period).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = compute_atr(df, period)
    atr = atr.replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(span=period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(span=period, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean()


# ------------------------- Zero-axis pattern (4 cond) --------------------

def _hist_turning(hist: pd.Series, window: int) -> pd.Series:
    """True at bar i if within the last `window` HIST bars (incl. i) the sign flips.

    Flip = transition from non-positive to positive (bull turn) OR
           from non-negative to negative (bear turn).
    The result has both directions encoded as ±1 (1 bull, -1 bear, 0 none).
    """
    h = hist.values
    out = np.zeros(len(h), dtype=np.float64)
    for i in range(window, len(h)):
        seg = h[i - window + 1: i + 1]
        if np.isnan(seg).any():
            continue
        # bull turn: at least one non-positive -> at least one positive (later)
        if (seg[:-1] <= 0).any() and (seg[1:] > 0).any():
            out[i] = 1.0
        elif (seg[:-1] >= 0).any() and (seg[1:] < 0).any():
            out[i] = -1.0
    return pd.Series(out, index=hist.index)


def zero_axis_pattern(
    df: pd.DataFrame,
    cfg: KineticConfig,
    higher_tf_aligned: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute zero-axis pattern flags.

    Returns DataFrame with columns:
        ema52, dif, dea, hist, price_dev, dif_norm, atr,
        cond_price, cond_dif, cond_hist, cond_concord,
        zero_axis (bool), turn_dir (±1)
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    dif, dea, hist = compute_macd(close, cfg)
    atr = compute_atr(df, cfg.atr_period)

    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif_norm = dif.abs() / close.replace(0, np.nan)

    # dynamic zero threshold for DIF
    dif_zero_thr = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr)

    cond_price = price_dev < cfg.calib_price_dev
    cond_dif = dif.abs() < dif_zero_thr
    turn_dir = _hist_turning(hist, cfg.macd_turn_window)
    cond_hist = turn_dir != 0
    if cfg.tf_concordance_need and higher_tf_aligned is not None:
        cond_concord = higher_tf_aligned.reindex(df.index).fillna(method="ffill").fillna(False).astype(bool)
    else:
        cond_concord = pd.Series(True, index=df.index)

    zero_axis = cond_price & cond_dif & cond_hist & cond_concord
    out = pd.DataFrame({
        "ema52": ema52, "dif": dif, "dea": dea, "hist": hist,
        "atr": atr, "price_dev": price_dev, "dif_norm": dif_norm,
        "cond_price": cond_price, "cond_dif": cond_dif,
        "cond_hist": cond_hist, "cond_concord": cond_concord,
        "turn_dir": turn_dir, "zero_axis": zero_axis,
    }, index=df.index)
    return out


# ------------------------- Exhaustion (0-number K-line) ------------------

def exhaustion_flags(df: pd.DataFrame, cfg: KineticConfig, za: pd.DataFrame) -> pd.DataFrame:
    """Long/short exhaustion (0-number K-line) flags.

    A bar is exh_long if the previous `exh_window` HIST bars were all <=0
    AND current HIST turns up (turn_dir==1). Symmetric for exh_short.
    """
    hist = za["hist"]
    turn_dir = za["turn_dir"]
    w = cfg.exh_window

    def _all_sign(seg_vals, sign):
        seg = np.asarray(seg_vals)
        if seg.size == 0 or np.isnan(seg).any():
            return False
        if sign >= 0:
            return (seg <= 0).all()
        return (seg >= 0).all()

    exh_long = np.zeros(len(hist), dtype=bool)
    exh_short = np.zeros(len(hist), dtype=bool)
    h = hist.values
    for i in range(w, len(h)):
        if turn_dir.iloc[i] == 1.0 and _all_sign(h[i - w: i], 1):
            exh_long[i] = True
        if turn_dir.iloc[i] == -1.0 and _all_sign(h[i - w: i], -1):
            exh_short[i] = True
    return pd.DataFrame({"exh_long": exh_long, "exh_short": exh_short}, index=df.index)


# ------------------------- Calibration -----------------------------------

def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """In-sample calibration: price_dev 25th pct, dif_norm 20th pct."""
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    dif, _, _ = compute_macd(close, cfg)
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif_norm = dif.abs() / close.replace(0, np.nan)
    pdv = float(np.nanpercentile(price_dev.dropna(), 25)) if price_dev.notna().any() else cfg.price_dev_threshold
    dnv = float(np.nanpercentile(dif_norm.dropna(), 20)) if dif_norm.notna().any() else cfg.dif_zero_min_pct
    # cap by spec defaults so calibration does not loosen the rule too much
    cfg.calib_price_dev = min(pdv, cfg.price_dev_threshold)
    cfg.calib_dif_norm = min(dnv, cfg.dif_zero_min_pct)
    return cfg


# ------------------------- compute_all -----------------------------------

def compute_all(df: pd.DataFrame, cfg: KineticConfig, higher_tf_aligned: pd.Series | None = None) -> pd.DataFrame:
    """Compute everything and return enriched DataFrame.

    Output columns (in addition to OHLCV):
        ema52, dif, dea, hist, atr, adx,
        price_dev, dif_norm,
        vol_confirm (volume > rolling mean * 1.0),
        exh_long, exh_short,
        zero_axis, turn_dir,
        cond_price, cond_dif, cond_hist, cond_concord
    """
    za = zero_axis_pattern(df, cfg, higher_tf_aligned)
    ex = exhaustion_flags(df, cfg, za)
    adx = compute_adx(df, cfg.adx_period)
    vol_window = max(5, cfg.exh_window)
    vol_confirm = df["volume"] > df["volume"].rolling(vol_window).mean().fillna(0)

    out = df.copy()
    for col in za.columns:
        out[col] = za[col]
    out["exh_long"] = ex["exh_long"]
    out["exh_short"] = ex["exh_short"]
    out["adx"] = adx
    out["vol_confirm"] = vol_confirm.fillna(False)
    return out
