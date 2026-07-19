"""Kinetic-theory indicators: zero-axis pattern, exhaustion, calibration, compute_all."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    # MACD / DIF
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # EMA for zero-axis reference (宋健毅 spec: EMA52)
    ema_period: int = 52
    # Zero-axis pattern thresholds
    price_dev_threshold: float = 0.025   # |close-ema52|/ema52 < 2.5%
    dif_zero_min_pct: float = 0.0015     # 0.15% of price
    dif_zero_atr_mult: float = 0.5       # 0.5 * ATR
    macd_turn_window: int = 3            # HIST sign-change within last 3 bars
    # Multi-timeframe concordance
    tf_concordance_need: int = 1
    tf_concordance_intervals: tuple = ("1d",)
    # Exhaustion (0号K线)
    exh_window: int = 8
    # ATR / ADX windows
    atr_period: int = 14
    adx_period: int = 14
    vol_ma_period: int = 20
    # Allow override from calibration
    calib_price_dev: Optional[float] = None
    calib_dif_norm: Optional[float] = None


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _macd(close: pd.Series, fast: int, slow: int, signal: int):
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    dif = ema_fast - ema_slow
    dea = _ema(dif, signal)
    hist = (dif - dea) * 2.0  # standard MACD histogram convention
    return dif, dea, hist


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _adx(df: pd.DataFrame, period: int) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm[plus_dm < 0] = 0.0
    minus_dm[minus_dm < 0] = 0.0
    cond = plus_dm > minus_dm
    plus_dm[~cond] = 0.0
    minus_dm[cond] = 0.0
    atr = _atr(df, period)
    plus_di = 100 * (plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan))
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


def _hist_sign_change(hist: pd.Series, window: int) -> pd.Series:
    """True at bar i if HIST sign changed within [i-window+1, i]."""
    sign = np.sign(hist.values)
    n = len(sign)
    out = np.zeros(n, dtype=bool)
    for i in range(1, n):
        s_now = sign[i]
        if s_now == 0:
            continue
        lo = max(0, i - window + 1)
        # search back in window for an opposite sign
        for j in range(i - 1, lo - 1, -1):
            s_prev = sign[j]
            if s_prev != 0 and s_prev != s_now:
                out[i] = True
                break
    return pd.Series(out, index=hist.index)


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Return DataFrame with zero-axis pattern boolean columns.

    Four conditions (宋健毅 归零轴):
      1. price_dev:  |close - ema52| / ema52 < threshold  (贴近均线)
      2. dif_zero:   |dif| < max(dif_zero_min_pct*price, dif_zero_atr_mult*atr)  (DIF归零)
      3. macd_turn:  HIST sign change within last macd_turn_window bars  (MACD转向)
      4. tf_concordance: higher-timeframe trend aligned  (多级别共振)
    """
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    ema52 = _ema(close, cfg.ema_period)
    dif, dea, hist = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr = _atr(df, cfg.atr_period)

    out["ema52"] = ema52
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["atr"] = atr
    out["price_dev"] = (close - ema52).abs() / ema52.replace(0, np.nan)
    out["dif_norm"] = dif.abs() / close.replace(0, np.nan)

    pd_thresh = cfg.calib_price_dev if cfg.calib_price_dev is not None else cfg.price_dev_threshold
    dn_thresh = cfg.calib_dif_norm if cfg.calib_dif_norm is not None else None

    cond1 = out["price_dev"] < pd_thresh

    dyn_dif = np.maximum(cfg.dif_zero_min_pct * close.values, cfg.dif_zero_atr_mult * atr.values)
    if dn_thresh is not None:
        # dynamic threshold also bounded by calibrated dif_norm
        dyn_dif = np.maximum(dyn_dif, dn_thresh * close.values)
    cond2 = dif.abs().values < dyn_dif

    out["macd_turn"] = _hist_sign_change(hist, cfg.macd_turn_window)
    cond3 = out["macd_turn"].values

    # tf_concordance filled by signals.py (aux dfs); default all True here
    if "tf_aligned" in df.columns:
        cond4 = df["tf_aligned"].fillna(False).values
    else:
        cond4 = np.ones(len(df), dtype=bool)

    out["za_long"] = cond1.values & cond2 & cond3 & cond4 & (hist.values > 0)
    out["za_short"] = cond1.values & cond2 & cond3 & cond4 & (hist.values < 0)
    out["za_any"] = out["za_long"] | out["za_short"]
    return out


def exhaustion(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """0号K线 exhaustion detection.

    exh_long:  after sustained downtrend (within exh_window), MACD HIST turns positive
               AND price near zero axis (handled at signal layer).
    exh_short: after sustained uptrend, HIST turns negative.
    """
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    ema52 = _ema(close, cfg.ema_period)
    dif, dea, hist = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    sign = np.sign(hist.values)
    n = len(sign)
    exh_long = np.zeros(n, dtype=bool)
    exh_short = np.zeros(n, dtype=bool)
    w = cfg.exh_window
    for i in range(w, n):
        if sign[i] != 1:
            continue
        # within prior w bars at least half are negative (sustained down move)
        prev = sign[i - w:i]
        if (prev < 0).sum() >= w // 2:
            exh_long[i] = True
    for i in range(w, n):
        if sign[i] != -1:
            continue
        prev = sign[i - w:i]
        if (prev > 0).sum() >= w // 2:
            exh_short[i] = True
    out["exh_long"] = exh_long
    out["exh_short"] = exh_short
    return out


def calibrate_thresholds(df_in: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """Sample-in calibration: price_dev 25th pct, dif_norm 20th pct."""
    za = zero_axis_pattern(df_in, cfg)
    pd_val = float(np.nanpercentile(za["price_dev"].values, 25)) if len(za) else cfg.price_dev_threshold
    dn_val = float(np.nanpercentile(za["dif_norm"].values, 20)) if len(za) else None
    cfg.calib_price_dev = pd_val
    cfg.calib_dif_norm = dn_val
    return cfg


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Compute and attach all indicator columns to df copy; return new frame."""
    out = df.copy()
    close = out["close"]
    ema52 = _ema(close, cfg.ema_period)
    dif, dea, hist = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr = _atr(out, cfg.atr_period)
    adx = _adx(out, cfg.adx_period)
    vol_ma = out["volume"].rolling(cfg.vol_ma_period, min_periods=1).mean()
    vol_confirm = (out["volume"] > vol_ma * 1.0).fillna(False)

    za = zero_axis_pattern(out, cfg)
    ex = exhaustion(out, cfg)

    out["ema52"] = ema52
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["atr"] = atr
    out["adx"] = adx
    out["vol_confirm"] = vol_confirm
    out["price_dev"] = za["price_dev"]
    out["dif_norm"] = za["dif_norm"]
    out["macd_turn"] = za["macd_turn"]
    out["za_long"] = za["za_long"]
    out["za_short"] = za["za_short"]
    out["za_any"] = za["za_any"]
    out["exh_long"] = ex["exh_long"]
    out["exh_short"] = ex["exh_short"]
    # Trend direction (DIF sign) — used for multi-timeframe concordance
    out["trend_long"] = (dif > 0).fillna(False)
    out["trend_short"] = (dif < 0).fillna(False)
    return out
