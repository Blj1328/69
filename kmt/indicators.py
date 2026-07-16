"""K-line Kinetic Theory indicators (spec-compliant).

Implements Song Jianyi's zero-axis (归零轴) pattern with 4 conditions:
  1. Price close to EMA52 (deviation < price_dev_threshold)
  2. DIF returns to zero (|DIF| < max(dif_zero_min_pct*price, dif_zero_atr_mult*ATR))
  3. MACD turning: in last macd_turn_window bars HIST flips sign
     (neg->pos = bullish turn, pos->neg = bearish turn)
  4. Multi-timeframe concordance (applied in signals.py via _concordance_aligned,
     needs higher-TF data; here we expose the per-bar base zero-axis = cond1&2&3)

Also: 0th-candle exhaustion (exh_long/exh_short) and volume confirmation.
"""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class KineticConfig:
    # zero-axis spec params
    ema_period: int = 52
    price_dev_threshold: float = 0.025
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    macd_turn_window: int = 3
    tf_concordance_need: bool = True
    tf_concordance_intervals: tuple = ("1d",)
    exh_window: int = 8
    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # ATR / ADX
    atr_period: int = 14
    adx_period: int = 14
    # volume
    vol_ma_period: int = 20
    vol_mult: float = 1.0


# ---------- primitives ----------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26,
                 signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    dif = ema(close, fast) - ema(close, slow)
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    atr = compute_atr(high, low, close, period).replace(0, np.nan)
    plus_di = 100 * ema(plus_dm, period) / atr
    minus_di = 100 * ema(minus_dm, period) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = ema(dx, period)
    return adx, plus_di, minus_di


def _hist_turn(hist: pd.Series, window: int) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Detect MACD HIST sign flip within last `window` bars.

    Returns (turn_up, turn_down, any_turn) boolean series.
    turn_up: HIST went from <=0 to >0 within the window (bullish turn).
    turn_down: HIST went from >=0 to <0 within the window (bearish turn).
    """
    sign = np.sign(hist)
    # a flip exists in window if min(sign)!=max(sign) over the window
    roll_min = sign.rolling(window).min()
    roll_max = sign.rolling(window).max()
    any_turn = (roll_min < 0) & (roll_max > 0)
    # direction: most recent nonzero sign
    # turn_up if flipped and current/last sign > 0; turn_down if < 0
    # use last nonzero sign over window
    def _last_nonzero(arr):
        a = arr[arr != 0]
        return a[-1] if len(a) else 0.0
    last_sign = sign.rolling(window).apply(_last_nonzero, raw=True).fillna(0.0)
    turn_up = any_turn & (last_sign > 0)
    turn_down = any_turn & (last_sign < 0)
    return turn_up, turn_down, any_turn


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig) -> Tuple[
        pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Base zero-axis (3 price-level conditions; concordance = 4th, added in signals).

    Returns (zero_axis, turn_up, turn_down, price_dev, dif_norm, atr, ema52).
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    atr = compute_atr(df["high"], df["low"], close, cfg.atr_period)
    dif, dea, hist = compute_macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    # condition 2: DIF near zero, dynamic threshold
    dif_threshold = pd.concat(
        [(cfg.dif_zero_min_pct * close).abs(),
         (cfg.dif_zero_atr_mult * atr).abs()],
        axis=1).max(axis=1)
    cond2 = dif.abs() < dif_threshold

    turn_up, turn_down, any_turn = _hist_turn(hist, cfg.macd_turn_window)
    # condition 3: MACD turning within window
    cond3 = any_turn

    # condition 1: price near EMA52
    cond1 = price_dev < cfg.price_dev_threshold

    zero_axis = cond1 & cond2 & cond3
    dif_norm = (dif / close).replace(0, np.nan)  # normalized DIF
    return zero_axis, turn_up, turn_down, price_dev, dif_norm, atr, ema52


def compute_exhaustion(hist: pd.Series, atr: pd.Series,
                       window: int = 8) -> Tuple[pd.Series, pd.Series]:
    """0th-candle exhaustion: momentum exhausting at an extreme.

    exh_long: HIST was deeply negative (downtrend) and is now turning up
              (lower magnitude / crossing up) -> bullish exhaustion.
    exh_short: HIST was deeply positive and is now turning down -> bearish exhaustion.
    """
    roll_min = hist.rolling(window).min()
    roll_max = hist.rolling(window).max()
    # magnitude shrinking vs previous bar AND recent extreme on the opposite side
    shrinking = hist.abs() < hist.shift(1).abs()
    exh_long = (roll_min < 0) & (hist > hist.shift(1)) & shrinking & (hist.shift(1) < 0)
    exh_short = (roll_max > 0) & (hist < hist.shift(1)) & shrinking & (hist.shift(1) > 0)
    return exh_long.fillna(False), exh_short.fillna(False)


def compute_vol_confirm(volume: pd.Series, period: int = 20,
                        mult: float = 1.0) -> pd.Series:
    vol_ma = volume.rolling(period).mean()
    return (volume > vol_ma * mult).fillna(False)


def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """In-sample calibration: price_dev 25th pct, |dif_norm| 20th pct.

    Returns a new KineticConfig with thresholds tightened to the in-sample
    distribution (more selective zero-axis).
    """
    cfg = copy.deepcopy(cfg)
    if "price_dev" in df.columns and df["price_dev"].notna().sum() > 10:
        q = float(df["price_dev"].quantile(0.25))
        if np.isfinite(q) and q > 0:
            cfg.price_dev_threshold = q
    if "dif_norm" in df.columns and df["dif_norm"].notna().sum() > 10:
        q = float(df["dif_norm"].abs().quantile(0.20))
        if np.isfinite(q) and q > 0:
            cfg.dif_zero_min_pct = q
    return cfg


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Attach all kinetic feature columns to df (copy).

    Produces columns: price_dev, dif_norm, atr, adx, vol_confirm,
    exh_long, exh_short, zero_axis (base 3-cond), turn_up, turn_down.
    """
    out = df.copy()
    zero_axis, turn_up, turn_down, price_dev, dif_norm, atr, ema52 = \
        zero_axis_pattern(df, cfg)
    _, _, hist = compute_macd(df["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    adx, plus_di, minus_di = compute_adx(df["high"], df["low"], df["close"], cfg.adx_period)
    exh_long, exh_short = compute_exhaustion(hist, atr, cfg.exh_window)
    vol_confirm = compute_vol_confirm(df["volume"], cfg.vol_ma_period, cfg.vol_mult)

    out["price_dev"] = price_dev
    out["dif_norm"] = dif_norm
    out["atr"] = atr
    out["adx"] = adx
    out["vol_confirm"] = vol_confirm
    out["exh_long"] = exh_long
    out["exh_short"] = exh_short
    out["zero_axis"] = zero_axis.fillna(False)
    out["turn_up"] = turn_up.fillna(False)
    out["turn_down"] = turn_down.fillna(False)
    out["hist"] = hist
    out["ema52"] = ema52
    return out
