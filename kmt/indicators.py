"""KMT indicators: EMA52, MACD, ATR, ADX, zero-axis pattern, exhaustion, concordance."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    # Spec params
    ema_period: int = 52
    price_dev_threshold: float = 0.025
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    macd_turn_window: int = 3
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    exh_window: int = 8
    # MACD / ATR / ADX / vol
    fast: int = 12
    slow: int = 26
    signal: int = 9
    atr_period: int = 14
    adx_period: int = 14
    vol_ma_period: int = 20


def _ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False).mean()


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def _adx(df: pd.DataFrame, period: int) -> pd.Series:
    h, l = df["high"], df["low"]
    up = h.diff()
    down = -l.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)
    atr = _atr(df, period)
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean()


def _macd(close: pd.Series, fast: int, slow: int, signal: int):
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    dif = ema_fast - ema_slow
    dea = _ema(dif, signal)
    hist = (dif - dea) * 2
    return dif, dea, hist


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Compute all indicator columns. df must have OHLCV columns."""
    df = df.copy()
    close = df["close"]
    df["ema52"] = _ema(close, cfg.ema_period)
    dif, dea, hist = _macd(close, cfg.fast, cfg.slow, cfg.signal)
    df["dif"] = dif
    df["dea"] = dea
    df["hist"] = hist
    df["atr"] = _atr(df, cfg.atr_period)
    df["adx"] = _adx(df, cfg.adx_period)
    df["vol_ma"] = df["volume"].rolling(cfg.vol_ma_period).mean()
    df["vol_confirm"] = df["volume"] > df["vol_ma"]
    # price deviation from EMA52
    df["price_dev"] = (close - df["ema52"]).abs() / df["ema52"]
    # normalized DIF (relative to price)
    df["dif_norm"] = dif.abs() / close
    # zero-axis 4 conditions
    # 1. price near EMA52
    cond1 = df["price_dev"] < cfg.price_dev_threshold
    # 2. DIF near zero with dynamic threshold max(dif_zero_min_pct*price, dif_zero_atr_mult*atr)
    dyn_thresh = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * df["atr"])
    cond2 = dif.abs() < dyn_thresh
    # 3. MACD HIST turn within last macd_turn_window bars (bull: neg->pos, bear: pos->neg)
    sign_hist = np.sign(hist)
    bull_turn = pd.Series(False, index=df.index)
    bear_turn = pd.Series(False, index=df.index)
    for i in range(1, cfg.macd_turn_window + 1):
        prev = sign_hist.shift(i)
        bull_turn = bull_turn | ((prev < 0) & (sign_hist > 0)).fillna(False)
        bear_turn = bear_turn | ((prev > 0) & (sign_hist < 0)).fillna(False)
    df["turn_bull"] = bull_turn
    df["turn_bear"] = bear_turn
    # 4. multi-TF concordance added in signals.py
    # zero_axis_base (cond1 & cond2 & cond3 either direction)
    df["zero_axis_base"] = cond1 & cond2 & (bull_turn | bear_turn)
    df["zero_axis_long"] = cond1 & cond2 & bull_turn
    df["zero_axis_short"] = cond1 & cond2 & bear_turn
    # exhaustion (0号K线): divergence at recent swing
    roll_low = close.rolling(cfg.exh_window).min()
    roll_high = close.rolling(cfg.exh_window).max()
    roll_dif_low = dif.rolling(cfg.exh_window).min()
    roll_dif_high = dif.rolling(cfg.exh_window).max()
    # bullish exhaustion: price near rolling low but DIF above its rolling low (positive divergence)
    df["exh_long"] = (close <= roll_low * 1.002) & (dif > roll_dif_low) & (dif < 0)
    # bearish exhaustion: price near rolling high but DIF below its rolling high (negative divergence)
    df["exh_short"] = (close >= roll_high * 0.998) & (dif < roll_dif_high) & (dif > 0)
    return df


def calibrate_thresholds(
    df: pd.DataFrame,
    cfg: KineticConfig,
    price_dev_quantile: float = 0.25,
    dif_norm_quantile: float = 0.20,
) -> KineticConfig:
    """Sample-internal calibration: set price_dev_threshold to 25th pct of price_dev,
    dif_zero_min_pct to 20th pct of dif_norm. Returns same cfg (mutated)."""
    pdv = df["price_dev"].dropna()
    dnv = df["dif_norm"].dropna()
    if len(pdv) > 10:
        cfg.price_dev_threshold = float(pdv.quantile(price_dev_quantile))
    if len(dnv) > 10:
        cfg.dif_zero_min_pct = float(dnv.quantile(dif_norm_quantile))
    return cfg


def recompute_zero_axis(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Recompute zero-axis columns after cfg thresholds have been calibrated."""
    close = df["close"]
    dif = df["dif"]
    hist = df["hist"]
    cond1 = df["price_dev"] < cfg.price_dev_threshold
    dyn_thresh = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * df["atr"])
    cond2 = dif.abs() < dyn_thresh
    sign_hist = np.sign(hist)
    bull_turn = pd.Series(False, index=df.index)
    bear_turn = pd.Series(False, index=df.index)
    for i in range(1, cfg.macd_turn_window + 1):
        prev = sign_hist.shift(i)
        bull_turn = bull_turn | ((prev < 0) & (sign_hist > 0)).fillna(False)
        bear_turn = bear_turn | ((prev > 0) & (sign_hist < 0)).fillna(False)
    df["turn_bull"] = bull_turn
    df["turn_bear"] = bear_turn
    df["zero_axis_base"] = cond1 & cond2 & (bull_turn | bear_turn)
    df["zero_axis_long"] = cond1 & cond2 & bull_turn
    df["zero_axis_short"] = cond1 & cond2 & bear_turn
    return df
