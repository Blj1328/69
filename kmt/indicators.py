"""Kinetic energy indicators per 宋健毅 K线动能理论 spec.

zero_axis_pattern = 4 conditions:
  1. 价格贴近EMA52  : |close-ema52| / ema52 < price_dev_threshold (2.5%)
  2. DIF归零动态阈值: |dif| < max(dif_zero_min_pct * close, dif_zero_atr_mult * atr)
  3. MACD转向       : within last macd_turn_window bars HIST crossed neg->pos (long) / pos->neg (short)
  4. 多级别共振      : higher-TF concordance (wired in signals.py)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple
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
    atr_period: int = 14
    adx_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    vol_ma_period: int = 20
    # Round-2 hypothesis: volume confirmation on entry (search finding "突破需成交量配合 ≥5日均量×1.5")
    # entry_vol_mult = 0.0 disables the filter (default backward-compatible).
    entry_vol_mult: float = 0.0
    entry_vol_window: int = 5


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (equivalent to EMA with alpha=1/period)."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return _wilder(tr, period)


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)
    atr = compute_atr(df, period)
    plus_di = 100 * _wilder(plus_dm, period) / atr
    minus_di = 100 * _wilder(minus_dm, period) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return _wilder(dx, period)


def compute_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9):
    close = df["close"]
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    dif = ema_fast - ema_slow
    dea = _ema(dif, signal)
    hist = 2.0 * (dif - dea)  # Chinese MACD convention
    return dif, dea, hist


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Attach all kinetic indicator columns to df. Concordance is added in signals.py."""
    out = df.copy()
    close = out["close"]

    ema = _ema(close, cfg.ema_period)
    out["ema52"] = ema
    dif, dea, hist = compute_macd(out, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["atr"] = compute_atr(out, cfg.atr_period)
    out["adx"] = compute_adx(out, cfg.adx_period)

    # normalized metrics
    out["price_dev"] = (close - ema).abs() / ema.replace(0, np.nan)
    out["dif_norm"] = dif.abs() / close.replace(0, np.nan)

    # --- zero-axis core conditions (1,2,3) ---
    # 1. price near EMA52
    za_price = out["price_dev"] < cfg.price_dev_threshold

    # 2. DIF near zero with dynamic threshold
    dif_thresh = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * out["atr"])
    za_dif = dif.abs() < dif_thresh

    # 3. MACD HIST turn within last macd_turn_window bars
    w = cfg.macd_turn_window
    hist_arr = hist.values
    n = len(hist_arr)
    turn_long = np.zeros(n, dtype=bool)
    turn_short = np.zeros(n, dtype=bool)
    for i in range(w, n):
        seg = hist_arr[i - w + 1: i + 1]  # last w bars including current
        if np.isnan(seg).any():
            continue
        # crossed from negative to positive somewhere in the window
        if (seg[0] < 0) and (seg[-1] > 0) and np.any(np.diff(np.sign(seg)) > 0):
            turn_long[i] = True
        if (seg[0] > 0) and (seg[-1] < 0) and np.any(np.diff(np.sign(seg)) < 0):
            turn_short[i] = True
    out["za_price"] = za_price
    out["za_dif"] = za_dif
    out["za_macd_turn_long"] = turn_long
    out["za_macd_turn_short"] = turn_short

    # --- exhaustion at 0th candle (0号K线竭尽) ---
    ew = cfg.exh_window
    hist_roll_min = hist.rolling(ew, min_periods=2).min()
    hist_roll_max = hist.rolling(ew, min_periods=2).max()
    # bullish exhaustion: HIST was deeply negative, now rising off the bottom
    exh_long = (
        (hist > hist.shift(1))
        & (hist.shift(1) < 0)
        & (hist_roll_min.shift(1) <= hist.shift(1))  # prior bar was at/near window low
    )
    # bearish exhaustion: HIST was strongly positive, now falling off the top
    exh_short = (
        (hist < hist.shift(1))
        & (hist.shift(1) > 0)
        & (hist_roll_max.shift(1) >= hist.shift(1))
    )
    out["exh_long"] = exh_long.fillna(False)
    out["exh_short"] = exh_short.fillna(False)

    # --- volume confirmation ---
    vol_ma = out["volume"].rolling(cfg.vol_ma_period, min_periods=5).mean()
    out["vol_confirm"] = (out["volume"] > vol_ma) & (out["volume"] > out["volume"].shift(1))

    # --- entry-side volume confirmation (Round-2 hypothesis) ---
    # vol_entry_confirm[i] = volume[i] > mean(volume[i-w+1 : i+1]) * mult
    # When entry_vol_mult <= 0, all True (disabled, backward-compatible).
    if cfg.entry_vol_mult > 0.0:
        vw = max(2, int(cfg.entry_vol_window))
        vol_ma_entry = out["volume"].rolling(vw, min_periods=2).mean()
        out["vol_entry_confirm"] = (out["volume"] > vol_ma_entry * cfg.entry_vol_mult).fillna(False)
    else:
        out["vol_entry_confirm"] = True

    # --- 动能底线 (kinetic bottom line) per Song Jianyi 0号K线 / 3号K线 theory ---
    # 0号K线 (long): 3 consecutive rising highs then a bar whose high fails to make new high.
    #   动能底线 = low of the 3号K线 (bar i-3). Used as uptrend trailing support.
    # 0号K线 (short): 3 consecutive falling lows then a bar whose low fails to make new low.
    #   动能底线 = high of the 3号K线 (bar i-3). Used as downtrend trailing resistance.
    # We store RAW event levels (NaN where no 0号K线 event). The backtest ratchets
    # per-position from entry -- a global running max/min would carry stale levels
    # from before the position and place stops on the wrong side of price.
    highs = out["high"].values
    lows = out["low"].values
    n = len(highs)
    kbl = np.full(n, np.nan)
    kbs = np.full(n, np.nan)
    for i in range(3, n):
        if (np.isfinite(highs[i-3]) and np.isfinite(highs[i-2]) and np.isfinite(highs[i-1])
                and highs[i-3] < highs[i-2] < highs[i-1] and highs[i] < highs[i-1]):
            kbl[i] = lows[i-3]
        if (np.isfinite(lows[i-3]) and np.isfinite(lows[i-2]) and np.isfinite(lows[i-1])
                and lows[i-3] > lows[i-2] > lows[i-1] and lows[i] > lows[i-1]):
            kbs[i] = highs[i-3]
    out["kinetic_bottom_long"] = kbl    # raw event levels (NaN = no event)
    out["kinetic_bottom_short"] = kbs   # raw event levels (NaN = no event)

    # --- regime ---
    regime = np.where((close > ema) & (dif > 0), 1,
             np.where((close < ema) & (dif < 0), -1, 0))
    out["regime"] = regime

    # --- signal quality (0..1) used optionally for sizing ---
    # stronger when price_dev and dif_norm are small (tighter to zero axis)
    pd_score = (1.0 - out["price_dev"].clip(0, cfg.price_dev_threshold) / cfg.price_dev_threshold).fillna(0)
    dn_score = (1.0 - (out["dif_norm"] / (cfg.dif_zero_min_pct * 5)).clip(0, 1)).fillna(0)
    out["signal_quality"] = (0.5 * pd_score + 0.5 * dn_score).clip(0, 1)

    return out


def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                         price_dev_pct: float = 25.0, dif_norm_pct: float = 20.0) -> KineticConfig:
    """In-sample calibration: set price_dev_threshold to 25th pct of price_dev,
    dif threshold via 20th pct of dif_norm (scaled back to a min_pct of price)."""
    new_cfg = KineticConfig(**cfg.__dict__)
    if "price_dev" in df.columns and len(df):
        v = df["price_dev"].dropna()
        if len(v):
            new_cfg.price_dev_threshold = float(np.percentile(v, price_dev_pct))
    if "dif_norm" in df.columns and len(df):
        v = df["dif_norm"].dropna()
        if len(v):
            new_cfg.dif_zero_min_pct = float(np.percentile(v, dif_norm_pct))
    # keep thresholds sane
    new_cfg.price_dev_threshold = max(0.005, min(0.05, new_cfg.price_dev_threshold))
    new_cfg.dif_zero_min_pct = max(0.0005, min(0.005, new_cfg.dif_zero_min_pct))
    return new_cfg
