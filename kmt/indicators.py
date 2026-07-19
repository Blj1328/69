"""Spec-compliant indicators for 宋健毅 K线动能理论.

KineticConfig defaults:
    ema_period=52, price_dev_threshold=0.025,
    dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5,
    macd_turn_window=3, tf_concordance_need=True,
    tf_concordance_intervals=("1d",), exh_window=8.

zero_axis_pattern implements 4 conditions:
    1) Price near EMA52 (|dev| < threshold, default 2.5%)
    2) DIF approaches zero with dynamic threshold max(pct*price, atr_mult*ATR)
    3) MACD HIST sign change within last macd_turn_window bars (neg->pos for long, pos->neg for short)
    4) Multi-timeframe concordance (passed in from signals._concordance_aligned)

calibrate_thresholds: in-sample price_dev 25th pct, dif_norm 20th pct.

compute_all produces columns:
    price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short
    (plus ema52, dif, dea, hist, za_long, za_short for downstream use)
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class KineticConfig:
    ema_period: int = 52
    price_dev_threshold: float = 0.025
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    macd_turn_window: int = 3
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    exh_window: int = 8
    atr_period: int = 14
    adx_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    vol_ma_period: int = 20


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    atr = compute_atr(df, period)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
                        index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
                         index=df.index)
    atr_safe = atr.replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr_safe
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean().fillna(0)


def compute_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9):
    close = df["close"]
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    # Chinese convention: MACD bar = 2 * (DIF - DEA)
    hist = 2 * (dif - dea)
    return dif, dea, hist


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig,
                      concord_long: pd.Series = None,
                      concord_short: pd.Series = None):
    """4-condition zero-axis pattern.

    Returns:
        za_long, za_short (bool Series), price_dev, dif_norm
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    atr = compute_atr(df, cfg.atr_period)
    dif, dea, hist = compute_macd(df, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    # Condition 1: |price - ema52| / ema52 < threshold
    price_dev = ((close - ema52) / ema52.replace(0, np.nan)).abs()
    cond1 = price_dev < cfg.price_dev_threshold

    # Condition 2: |DIF| <= max(dif_zero_min_pct * price, dif_zero_atr_mult * ATR)
    dyn_thr = pd.concat(
        [(cfg.dif_zero_min_pct * close).abs(), (cfg.dif_zero_atr_mult * atr).abs()],
        axis=1,
    ).max(axis=1)
    cond2 = dif.abs() <= dyn_thr

    # Condition 3: MACD HIST sign change within last macd_turn_window bars
    hist_sign = np.sign(hist.fillna(0))
    prev_sign = hist_sign.shift(1).fillna(0)
    turn_long_event = (prev_sign <= 0) & (hist_sign > 0)   # neg -> pos
    turn_short_event = (prev_sign >= 0) & (hist_sign < 0)  # pos -> neg
    turn_long_recent = turn_long_event.rolling(cfg.macd_turn_window).max().fillna(0).astype(bool)
    turn_short_recent = turn_short_event.rolling(cfg.macd_turn_window).max().fillna(0).astype(bool)
    cond3_long = turn_long_recent & (hist > 0)
    cond3_short = turn_short_recent & (hist < 0)

    # Condition 4: multi-timeframe concordance (computed in signals._concordance_aligned)
    if concord_long is None:
        concord_long = pd.Series(True, index=df.index)
    if concord_short is None:
        concord_short = pd.Series(True, index=df.index)
    cond4_long = concord_long.astype(bool)
    cond4_short = concord_short.astype(bool)

    za_long = cond1 & cond2 & cond3_long & cond4_long
    za_short = cond1 & cond2 & cond3_short & cond4_short

    dif_norm = dif.abs() / close.replace(0, np.nan)
    return za_long, za_short, price_dev, dif_norm


def exhaustion(df: pd.DataFrame, cfg: KineticConfig):
    """0号K线 exhaustion: local extremum within exh_window + intrabar reversal.

    Long exhaustion: this bar's low is the rolling min, close > low, close up.
    Short exhaustion: this bar's high is the rolling max, close < high, close down.
    """
    high, low, close = df["high"], df["low"], df["close"]
    n = cfg.exh_window
    roll_max = high.rolling(n).max()
    roll_min = low.rolling(n).min()
    exh_long = (low <= roll_min) & (close > low) & (close.diff() > 0)
    exh_short = (high >= roll_max) & (close < high) & (close.diff() < 0)
    return exh_long, exh_short


def vol_confirm(df: pd.DataFrame, period: int = 20) -> pd.Series:
    vol = df["volume"]
    vol_ma = vol.rolling(period).mean()
    return vol > vol_ma


def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                         price_dev_q: float = 0.25,
                         dif_norm_q: float = 0.20) -> KineticConfig:
    """In-sample calibration:
        price_dev_threshold <- 25th percentile of |price_dev|
        dif_zero_min_pct    <- 20th percentile of |DIF| / price
    Mutates and returns cfg.
    """
    ema52 = ema(df["close"], cfg.ema_period)
    price_dev_raw = ((df["close"] - ema52) / ema52.replace(0, np.nan)).abs().dropna()
    dif, _, _ = compute_macd(df, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    dif_norm = (dif.abs() / df["close"].replace(0, np.nan)).dropna()
    if len(price_dev_raw) > 10:
        cfg.price_dev_threshold = float(np.quantile(price_dev_raw, price_dev_q))
    if len(dif_norm) > 10:
        cfg.dif_zero_min_pct = float(np.quantile(dif_norm, dif_norm_q))
    return cfg


def compute_all(df: pd.DataFrame, cfg: KineticConfig,
                concord_long: pd.Series = None,
                concord_short: pd.Series = None) -> pd.DataFrame:
    """Compute all indicators + zero-axis pattern, append columns to df.

    Produces: price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short
              ema52, dif, dea, hist, za_long, za_short (intermediate)
    """
    df = df.copy()
    close = df["close"]
    df["ema52"] = ema(close, cfg.ema_period)
    df["atr"] = compute_atr(df, cfg.atr_period)
    df["adx"] = compute_adx(df, cfg.adx_period)
    dif, dea, hist = compute_macd(df, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    df["dif"] = dif
    df["dea"] = dea
    df["hist"] = hist
    df["dif_norm"] = dif.abs() / close.replace(0, np.nan)
    df["price_dev"] = ((close - df["ema52"]) / df["ema52"].replace(0, np.nan)).abs()

    za_long, za_short, _, _ = zero_axis_pattern(df, cfg, concord_long, concord_short)
    df["za_long"] = za_long
    df["za_short"] = za_short

    exh_long, exh_short = exhaustion(df, cfg)
    df["exh_long"] = exh_long
    df["exh_short"] = exh_short

    df["vol_confirm"] = vol_confirm(df, cfg.vol_ma_period)
    return df
