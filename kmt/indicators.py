"""K-line Kinetic Theory indicators.

Implements zero-axis pattern with 4 conditions:
  1) Price close to EMA52 (price_dev < threshold)
  2) DIF near zero using dynamic threshold max(0.15%*price, 0.5*ATR)
  3) MACD HIST sign flip within last `macd_turn_window` bars
  4) Multi-timeframe concordance (e.g. 1d trend aligned)
"""
from dataclasses import dataclass, field
from typing import Sequence, Tuple, Optional
import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    ema_period: int = 52
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    price_dev_threshold: float = 0.025
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    macd_turn_window: int = 3
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    exh_window: int = 8
    vol_confirm_window: int = 20
    vol_confirm_ratio: float = 1.2
    atr_period: int = 14
    adx_period: int = 14
    calib_price_dev: Optional[float] = None
    calib_dif_norm: Optional[float] = None


# ---------- helpers ----------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def macd(close: pd.Series, fast: int, slow: int, signal: int):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0  # standard MACD histogram * 2 (Chinese convention)
    return dif, dea, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


# ---------- exhaustion (0号K线) ----------

def exhaustion_flags(df: pd.DataFrame, window: int = 8) -> Tuple[pd.Series, pd.Series]:
    """Long/short exhaustion flags based on local extremes + reversal candle.

    exh_long:  recent `window` low made a new local min and current bar closes up
    exh_short: recent `window` high made a new local max and current bar closes down
    """
    low = df["low"]
    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    roll_min = low.rolling(window).min()
    roll_max = high.rolling(window).max()
    # current bar's low is near the rolling min (within 0.1%)
    near_low = (low - roll_min).abs() / roll_min.replace(0, np.nan) < 0.005
    near_high = (high - roll_max).abs() / roll_max.replace(0, np.nan) < 0.005
    up_close = close > open_
    down_close = close < open_

    exh_long = near_low & up_close
    exh_short = near_high & down_close
    return exh_long.fillna(False), exh_short.fillna(False)


# ---------- MACD turn (HIST sign flip in last N bars) ----------

def macd_turn_signal(hist: pd.Series, window: int = 3) -> Tuple[pd.Series, pd.Series]:
    """Return (turn_long, turn_short):
       turn_long  = at least one HIST sign change -→+ within the last `window` bars
       turn_short = at least one HIST sign change +→- within the last `window` bars
    """
    sign = np.sign(hist.values)
    n = len(sign)
    turn_long = np.zeros(n, dtype=bool)
    turn_short = np.zeros(n, dtype=bool)
    for i in range(1, n):
        start = max(1, i - window + 1)
        seg = sign[start:i + 1]
        # any transition -→+ ?
        for k in range(1, len(seg)):
            if seg[k - 1] < 0 and seg[k] > 0:
                turn_long[i] = True
                break
        for k in range(1, len(seg)):
            if seg[k - 1] > 0 and seg[k] < 0:
                turn_short[i] = True
                break
    return pd.Series(turn_long, index=hist.index), pd.Series(turn_short, index=hist.index)


# ---------- zero-axis pattern ----------

def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig,
                      concordance_long: Optional[pd.Series] = None,
                      concordance_short: Optional[pd.Series] = None) -> Tuple[pd.Series, pd.Series]:
    """Return (za_long, za_short) boolean Series.

    Four conditions (all must hold):
      1) price_dev = |close - ema52| / ema52 < threshold
      2) |DIF| <= max(dif_zero_min_pct * price, dif_zero_atr_mult * ATR)
      3) MACD HIST sign flip within last `macd_turn_window` bars (direction aligned)
      4) multi-timeframe concordance aligned (if enabled)
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    dif, dea, hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr_ = atr(df, cfg.atr_period)

    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    # Normalize DIF magnitude relative to price
    dif_norm = dif.abs() / close.replace(0, np.nan)
    threshold = cfg.price_dev_threshold
    if cfg.calib_price_dev is not None:
        threshold = cfg.calib_price_dev

    # Condition 1
    c1 = price_dev < threshold

    # Condition 2: |DIF| <= max(0.15% * price, 0.5 * ATR)
    dif_floor = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr_)
    c2 = dif.abs() <= dif_floor

    # Condition 3: MACD HIST turn
    turn_long, turn_short = macd_turn_signal(hist, cfg.macd_turn_window)
    c3_long = turn_long
    c3_short = turn_short

    # Condition 4: multi-timeframe concordance
    if cfg.tf_concordance_need:
        if concordance_long is None:
            concordance_long = pd.Series(True, index=df.index)
        if concordance_short is None:
            concordance_short = pd.Series(True, index=df.index)
        c4_long = concordance_long.reindex(df.index).fillna(False).astype(bool)
        c4_short = concordance_short.reindex(df.index).fillna(False).astype(bool)
    else:
        c4_long = pd.Series(True, index=df.index)
        c4_short = pd.Series(True, index=df.index)

    za_long = (c1 & c2 & c3_long & c4_long).fillna(False)
    za_short = (c1 & c2 & c3_short & c4_short).fillna(False)
    return za_long, za_short


# ---------- calibration ----------

def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """Sample-in calibration:
       - price_dev_threshold = 25th percentile of |close-ema52|/ema52
       - dif_zero threshold   = 20th percentile of |DIF|/price
    Mutates and returns cfg.
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif, _, _ = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    dif_norm = dif.abs() / close.replace(0, np.nan)

    pd_valid = price_dev.dropna()
    dn_valid = dif_norm.dropna()
    if len(pd_valid) > 10:
        cfg.calib_price_dev = float(np.nanpercentile(pd_valid.values, 25))
    if len(dn_valid) > 10:
        cfg.calib_dif_norm = float(np.nanpercentile(dn_valid.values, 20))
    return cfg


# ---------- compute_all ----------

def compute_all(df: pd.DataFrame, cfg: KineticConfig,
                concordance_long: Optional[pd.Series] = None,
                concordance_short: Optional[pd.Series] = None) -> pd.DataFrame:
    """Produce a feature frame with: price_dev, dif_norm, atr, adx,
       vol_confirm, exh_long, exh_short."""
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    dif, dea, hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr_ = atr(df, cfg.atr_period)

    out["price_dev"] = (close - ema52).abs() / ema52.replace(0, np.nan)
    out["dif_norm"] = dif.abs() / close.replace(0, np.nan)
    out["atr"] = atr_
    out["adx"] = adx(df, cfg.adx_period)

    # Volume confirmation: current volume > vol_confirm_ratio * rolling mean
    if "volume" in df.columns:
        vol_ma = df["volume"].rolling(cfg.vol_confirm_window).mean()
        out["vol_confirm"] = (df["volume"] > cfg.vol_confirm_ratio * vol_ma).fillna(False)
    else:
        out["vol_confirm"] = True

    exh_long, exh_short = exhaustion_flags(df, cfg.exh_window)
    out["exh_long"] = exh_long
    out["exh_short"] = exh_short

    return out
