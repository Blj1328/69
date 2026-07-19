"""Kinetic Theory indicators (spec-compliant).

Implements:
- KineticConfig with spec params: ema_period=52, price_dev_threshold=0.025,
  dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5, macd_turn_window=3,
  tf_concordance_need, tf_concordance_intervals=("1d",), exh_window=8.
- zero_axis_pattern: 4 conditions
    1) Price near EMA52: |close-ema52|/ema52 < price_dev_threshold
    2) DIF near zero: |dif| < max(dif_zero_min_pct*price, dif_zero_atr_mult*atr)
    3) MACD turning: within last macd_turn_window bars, HIST sign changed
    4) Multi-timeframe concordance (applied in signals.py)
- calibrate_thresholds: sample-in quantile calibration
- compute_all: produces price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short
"""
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
    # standard MACD params
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    adx_period: int = 14


def _ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False).mean()


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    dif = ema_fast - ema_slow
    dea = _ema(dif, signal)
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """4-condition zero-axis pattern (concordance added in signals).

    Returns df with: ema52, dif, dea, hist, atr, price_dev, dif_norm, zero_axis_base.
    """
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema = _ema(close, cfg.ema_period)
    dif, dea, hist = compute_macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr = compute_atr(high, low, close, cfg.atr_period)

    price_dev = (close - ema).abs() / ema
    # dynamic DIF zero threshold: max(min_pct*price, atr_mult*atr)
    dif_zero_threshold = pd.concat(
        [cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr],
        axis=1,
    ).max(axis=1)
    dif_norm = dif.abs() / dif_zero_threshold.replace(0, np.nan)  # <1 means near zero

    cond1 = price_dev < cfg.price_dev_threshold
    cond2 = dif_norm < 1.0

    # cond3: HIST sign change within last macd_turn_window bars (pos->neg or neg->pos)
    sign = np.sign(hist.fillna(0))
    turn = pd.Series(False, index=df.index)
    for k in range(1, cfg.macd_turn_window + 1):
        prev_sign = pd.Series(sign, index=df.index).shift(k)
        change = (sign != prev_sign) & (prev_sign != 0) & (sign != 0)
        turn = turn | change.fillna(False)
    cond3 = turn

    df["ema52"] = ema
    df["dif"] = dif
    df["dea"] = dea
    df["hist"] = hist
    df["atr"] = atr
    df["price_dev"] = price_dev
    df["dif_norm"] = dif_norm
    df["zero_axis_base"] = (cond1 & cond2 & cond3).fillna(False)
    return df


def exhaustion(df: pd.DataFrame, cfg: KineticConfig):
    """0号K线 exhaustion: at N-bar extreme with volume confirmation."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    vol = df["volume"]
    w = cfg.exh_window

    roll_low = low.rolling(w).min()
    roll_high = high.rolling(w).max()
    vol_ma = vol.rolling(w).mean()

    # long exhaustion: bar's low touches/extends rolling low, close>open (recovery), volume above avg
    exh_long = ((low <= roll_low) & (close > open_) & (vol > vol_ma)).fillna(False)
    exh_short = ((high >= roll_high) & (close < open_) & (vol > vol_ma)).fillna(False)
    return exh_long, exh_short


def calibrate_thresholds(
    df: pd.DataFrame,
    cfg: KineticConfig,
    price_dev_quantile: float = 0.25,
    dif_norm_quantile: float = 0.20,
):
    """Sample-in calibration: adjust price_dev_threshold to in-sample 25th pct of price_dev.
    Returns (new_cfg, df_with_indicators).
    """
    if "price_dev" not in df.columns:
        df = zero_axis_pattern(df, cfg)
    pd_new = float(df["price_dev"].dropna().quantile(price_dev_quantile))
    pd_new = max(pd_new, 0.005)  # floor to avoid degenerate
    # Also tighten dif normalization via lowering threshold (use 20th pct of dif_norm)
    # dif_norm is already a ratio; we keep dif_zero_min_pct/atrr_mult as spec default
    cfg2 = KineticConfig(
        ema_period=cfg.ema_period,
        price_dev_threshold=pd_new,
        dif_zero_min_pct=cfg.dif_zero_min_pct,
        dif_zero_atr_mult=cfg.dif_zero_atr_mult,
        macd_turn_window=cfg.macd_turn_window,
        tf_concordance_need=cfg.tf_concordance_need,
        tf_concordance_intervals=cfg.tf_concordance_intervals,
        exh_window=cfg.exh_window,
        macd_fast=cfg.macd_fast,
        macd_slow=cfg.macd_slow,
        macd_signal=cfg.macd_signal,
        atr_period=cfg.atr_period,
        adx_period=cfg.adx_period,
    )
    return cfg2, df


def compute_kinetic_bottom_line(df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """Compute the theory's 动能底线 (3号K线's extreme) for each bar.

    Original 宋健毅 theory:
      - Uptrend 0号K线: a bar whose HIGH does not make a new high (vs previous bar).
        Count back `lookback` bars (default 3); the 3号K线 = bar (i - lookback).
        Its LOW = uptrend 动能底线 (support).
      - Downtrend 0号K线: a bar whose LOW does not make a new low (vs previous bar).
        The 3号K线 = bar (i - lookback). Its HIGH = downtrend 动能底线 (resistance).

    The 动能底线 ratchets: long line only moves UP (toward higher prices);
    short line only moves DOWN. Once set, it stays until a new 0号K线 pattern
    produces a stricter (higher for long / lower for short) value.

    Output columns: kinetic_bl_long, kinetic_bl_short.
    Bar i's value is finalized at bar i's close (lookback-safe for trail updates
    using prev_row).

    Returns df with kinetic_bl_long / kinetic_bl_short columns.
    """
    df = df.copy()
    n = len(df)
    bl_long = np.full(n, np.nan)
    bl_short = np.full(n, np.nan)

    highs = df["high"].values
    lows = df["low"].values

    cur_long = np.nan
    cur_short = np.nan

    for i in range(lookback, n):
        # uptrend 0号K线 pattern at bar i:
        #   previous 3 bars strictly rising (highs increasing),
        #   bar i's high < highs[i-1] (didn't make new high)
        if (
            highs[i - lookback] < highs[i - lookback + 1] < highs[i - 1]
            and highs[i] < highs[i - 1]
        ):
            new_bl = lows[i - lookback]  # 3号K线's low
            if not np.isnan(new_bl):
                if np.isnan(cur_long) or new_bl > cur_long:
                    cur_long = new_bl  # ratchet up
        bl_long[i] = cur_long

        # downtrend 0号K线 pattern at bar i:
        #   previous 3 bars strictly falling (lows decreasing),
        #   bar i's low > lows[i-1] (didn't make new low)
        if (
            lows[i - lookback] > lows[i - lookback + 1] > lows[i - 1]
            and lows[i] > lows[i - 1]
        ):
            new_bl = highs[i - lookback]  # 3号K线's high
            if not np.isnan(new_bl):
                if np.isnan(cur_short) or new_bl < cur_short:
                    cur_short = new_bl  # ratchet down
        bl_short[i] = cur_short

    df["kinetic_bl_long"] = bl_long
    df["kinetic_bl_short"] = bl_short
    return df


def compute_all(df: pd.DataFrame, cfg: KineticConfig, higher_tf_data=None) -> pd.DataFrame:
    """Compute all indicators: produces price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short."""
    df = zero_axis_pattern(df, cfg)
    adx = compute_adx(df["high"], df["low"], df["close"], cfg.adx_period)
    df["adx"] = adx

    vol = df["volume"]
    df["vol_confirm"] = (vol > vol.rolling(cfg.exh_window).mean()).fillna(False)

    exh_long, exh_short = exhaustion(df, cfg)
    df["exh_long"] = exh_long
    df["exh_short"] = exh_short

    # theory's kinetic bottom line (3号K线 extreme) for kinetic_3k exit mode
    df = compute_kinetic_bottom_line(df, lookback=3)

    return df
