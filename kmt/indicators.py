"""Kinetic indicators: zero-axis pattern, exhaustion, calibration.

Implements Song Jianyi's "K-line Kinetic Theory" core pattern:

zero_axis_pattern (4 conditions, all must hold):
    1. price_dev: |close - ema52| / ema52 < price_dev_threshold (default 2.5%)
    2. cond_dif_zero: |DIF| < max(0.15% * price, 0.5 * ATR)   (dynamic threshold)
    3. cond_macd_turn: within last macd_turn_window bars, HIST crosses zero
                       (neg -> pos for bullish, pos -> neg for bearish)
    4. cond_concordance: multi-timeframe agreement (filled by signals.py via
                         _concordance_aligned; here we just expose the building blocks)
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional
import numpy as np
import pandas as pd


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
    # auxiliary periods
    atr_period: int = 14
    adx_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    vol_ma_period: int = 20


# ----------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return true_range(df).ewm(span=period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    up = high.diff()
    down = -low.diff()
    plus_dm = ((up > down) & (up > 0)) * up
    minus_dm = ((down > up) & (down > 0)) * down
    atr_val = atr(df, period).replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(span=period, adjust=False).mean() / atr_val
    minus_di = 100.0 * minus_dm.ewm(span=period, adjust=False).mean() / atr_val
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = (dif - dea) * 2.0
    return dif, dea, hist


# ----------------------------------------------------------------------------
# MACD turn detection (with direction)
# ----------------------------------------------------------------------------

def _macd_turn_with_direction(hist: pd.Series, window: int = 3) -> pd.Series:
    """Return Series of:
        +1 if within last `window` bars HIST crossed from negative to positive
        -1 if crossed from positive to negative
         0 otherwise
    Direction = sign of the most recent non-zero HIST in the window.
    """
    sign = np.sign(hist.values)
    n = len(sign)
    out = np.zeros(n, dtype=int)
    for i in range(window, n):
        w = sign[i - window + 1 : i + 1]
        has_pos = np.any(w > 0)
        has_neg = np.any(w < 0)
        if has_pos and has_neg:
            # find most recent non-zero in window
            last = 0
            for j in range(i, i - window, -1):
                if sign[j] != 0:
                    last = int(sign[j])
                    break
            out[i] = last
    return pd.Series(out, index=hist.index)


# ----------------------------------------------------------------------------
# zero-axis pattern (4 conditions)
# ----------------------------------------------------------------------------

def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig) -> dict:
    """Compute the 4 building blocks of the zero-axis pattern.

    Returns dict with:
        ema52, price_dev, atr, dif, dea, hist,
        cond_price       (|close-ema52|/ema52 < threshold)
        cond_dif_zero    (|DIF| < max(0.15%*price, 0.5*ATR))
        cond_macd_turn   (HIST crossed zero in last macd_turn_window bars)
        macd_turn_dir    (+1/-1 direction of the most recent cross)
        dif_norm         (|DIF| / dynamic threshold, for calibration)
    Multi-TF concordance is appended in signals.generate_signals.
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    price_dev = (close - ema52).abs() / ema52

    atr_val = atr(df, cfg.atr_period)
    dif, dea, hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    # dynamic DIF zero threshold: max(0.15% * price, 0.5 * ATR)
    dif_zero_thresh = pd.concat(
        [cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr_val],
        axis=1,
    ).max(axis=1)
    cond_dif_zero = dif.abs() < dif_zero_thresh
    dif_norm = dif.abs() / dif_zero_thresh.replace(0, np.nan)

    # MACD turn with direction
    macd_turn_dir = _macd_turn_with_direction(hist, cfg.macd_turn_window)
    cond_macd_turn = macd_turn_dir != 0

    cond_price = price_dev < cfg.price_dev_threshold

    return {
        "ema52": ema52,
        "price_dev": price_dev,
        "atr": atr_val,
        "dif": dif,
        "dea": dea,
        "hist": hist,
        "cond_price": cond_price,
        "cond_dif_zero": cond_dif_zero,
        "cond_macd_turn": cond_macd_turn,
        "macd_turn_dir": macd_turn_dir,
        "dif_norm": dif_norm,
    }


# ----------------------------------------------------------------------------
# 0-bar exhaustion
# ----------------------------------------------------------------------------

def exhaustion(df: pd.DataFrame, cfg: KineticConfig):
    """Detect 0-bar exhaustion (local reversal at kinetic extreme).

    exh_long  : low near rolling min AND close > open (bullish reversal)
    exh_short : high near rolling max AND close < open (bearish reversal)
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    w = cfg.exh_window

    rolling_low = low.rolling(w).min()
    rolling_high = high.rolling(w).max()

    # tolerance: 0.1% of price
    tol_low = rolling_low * 1.001
    tol_high = rolling_high * 0.999

    exh_long = (low <= tol_low) & (close > open_)
    exh_short = (high >= tol_high) & (close < open_)
    return exh_long, exh_short


def volume_confirm(df: pd.DataFrame, period: int = 20) -> pd.Series:
    vol = df["volume"]
    vol_ma = vol.rolling(period).mean()
    return vol > vol_ma


# ----------------------------------------------------------------------------
# in-sample calibration
# ----------------------------------------------------------------------------

def calibrate_thresholds(
    df: pd.DataFrame,
    cfg: KineticConfig,
    price_dev_quantile: float = 0.25,
    dif_norm_quantile: float = 0.20,
):
    """Calibrate price_dev_threshold and dif-zero threshold on in-sample data.

    Returns:
        new_cfg: KineticConfig with calibrated price_dev_threshold
        info: dict with the calibrated quantiles
    """
    out = zero_axis_pattern(df, cfg)
    pd_q = out["price_dev"].quantile(price_dev_quantile)
    dn_q = out["dif_norm"].quantile(dif_norm_quantile)

    # floor price_dev_threshold so we don't go absurdly tight
    new_threshold = float(max(pd_q, 0.005))

    new_cfg = KineticConfig(
        ema_period=cfg.ema_period,
        price_dev_threshold=new_threshold,
        dif_zero_min_pct=cfg.dif_zero_min_pct,
        dif_zero_atr_mult=cfg.dif_zero_atr_mult,
        macd_turn_window=cfg.macd_turn_window,
        tf_concordance_need=cfg.tf_concordance_need,
        tf_concordance_intervals=cfg.tf_concordance_intervals,
        exh_window=cfg.exh_window,
        atr_period=cfg.atr_period,
        adx_period=cfg.adx_period,
        macd_fast=cfg.macd_fast,
        macd_slow=cfg.macd_slow,
        macd_signal=cfg.macd_signal,
        vol_ma_period=cfg.vol_ma_period,
    )
    info = {
        "price_dev_threshold": new_threshold,
        "dif_norm_threshold": float(dn_q),
        "price_dev_q25": float(pd_q),
    }
    return new_cfg, info


# ----------------------------------------------------------------------------
# compute_all: indicator matrix
# ----------------------------------------------------------------------------

def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Compute the full indicator matrix.

    Output columns:
        price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short,
        cond_price, cond_dif_zero, cond_macd_turn, macd_turn_dir,
        dif, dea, hist, ema52
    """
    out = zero_axis_pattern(df, cfg)
    exh_long, exh_short = exhaustion(df, cfg)
    vol_conf = volume_confirm(df, cfg.vol_ma_period)
    adx_val = adx(df, cfg.adx_period)

    result = pd.DataFrame(index=df.index)
    result["price_dev"] = out["price_dev"]
    result["dif_norm"] = out["dif_norm"]
    result["atr"] = out["atr"]
    result["adx"] = adx_val
    result["vol_confirm"] = vol_conf
    result["exh_long"] = exh_long
    result["exh_short"] = exh_short
    result["cond_price"] = out["cond_price"]
    result["cond_dif_zero"] = out["cond_dif_zero"]
    result["cond_macd_turn"] = out["cond_macd_turn"]
    result["macd_turn_dir"] = out["macd_turn_dir"]
    result["dif"] = out["dif"]
    result["dea"] = out["dea"]
    result["hist"] = out["hist"]
    result["ema52"] = out["ema52"]
    return result
