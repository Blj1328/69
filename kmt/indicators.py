"""Indicators for 宋健毅 K线动能理论.

Implements the spec-compliant zero-axis pattern (归零轴) with 4 conditions:
  1. Price close to EMA52 (relative deviation < price_dev_threshold)
  2. DIF near zero with dynamic threshold max(dif_zero_min_pct*price, dif_zero_atr_mult*ATR)
  3. MACD HIST sign change in last macd_turn_window bars
  4. Multi-timeframe concordance (computed in compute_all, applied in signals)
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    # Zero-axis / kinetic pattern params
    ema_period: int = 52
    price_dev_threshold: float = 0.025          # cond1: |close-ema52|/ema52 < 2.5%
    dif_zero_min_pct: float = 0.0015            # cond2 floor: 0.15% of price
    dif_zero_atr_mult: float = 0.5             # cond2 floor: 0.5 * ATR
    macd_turn_window: int = 3                   # cond3: look back N bars for HIST sign flip
    # Multi-TF concordance
    tf_concordance_need: bool = True
    tf_concordance_intervals: tuple = ("1d",)
    exh_window: int = 8                         # 0号K线 exhaustion window
    # MACD (Chinese standard: DIF = ema_fast - ema_slow, HIST = (DIF-DEA)*2)
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # ATR / ADX / volume
    atr_period: int = 14
    adx_period: int = 14
    vol_ma_window: int = 20


# ----------------------- low-level helpers -----------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = compute_atr(df, period)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx.fillna(0.0)


def compute_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9):
    """Returns (DIF, DEA, HIST) where HIST = (DIF-DEA)*2 (Chinese convention)."""
    close = df["close"]
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = (dif - dea) * 2.0
    return dif, dea, hist


# ----------------------- zero-axis pattern -----------------------

def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Compute conditions 1-3 of the zero-axis pattern (归零轴).
    Returns a DataFrame with intermediate columns + 'zero_axis' boolean.
    Condition 4 (multi-TF concordance) is computed in compute_all() because
    it needs higher-timeframe data, then signals.py combines them.
    """
    out = pd.DataFrame(index=df.index)
    close = df["close"]

    ema52 = ema(close, cfg.ema_period)
    out["ema52"] = ema52
    out["price_dev"] = (close - ema52) / ema52           # signed relative deviation
    out["price_dev_abs"] = out["price_dev"].abs()

    atr = compute_atr(df, cfg.atr_period)
    out["atr"] = atr

    dif, dea, hist = compute_macd(df, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["dif_norm"] = dif / close                       # DIF normalized by price

    # Condition 1: price_dev absolute < price_dev_threshold
    cond1 = out["price_dev_abs"] < cfg.price_dev_threshold

    # Condition 2: |DIF| < max(dif_zero_min_pct * price, dif_zero_atr_mult * ATR)
    dif_zero_thresh = np.maximum(
        cfg.dif_zero_min_pct * close.values,
        cfg.dif_zero_atr_mult * atr.values,
    )
    cond2 = (dif.abs().values < dif_zero_thresh)

    # Condition 3: HIST sign change within the last macd_turn_window bars.
    # We mark a turn at bar i when sign(hist[i]) differs from sign(hist[i-w])
    # (and both are non-zero). Direction (bull/bear) is derived in signals.py.
    w = cfg.macd_turn_window
    sign = np.sign(hist.values)
    sign_w_ago = np.zeros_like(sign)
    sign_w_ago[w:] = sign[:-w]
    # treat 0 as missing -> no turn when either side is 0
    valid = (sign != 0) & (sign_w_ago != 0)
    turn_in_window = valid & (sign != sign_w_ago)
    cond3 = pd.Series(turn_in_window, index=df.index)

    out["zero_axis"] = cond1.values & cond2 & cond3.values
    out["hist_turn"] = cond3
    out["hist_sign"] = sign
    return out


# ----------------------- exhaustion pattern (0号K线) -----------------------

def exhaustion_pattern(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """0号K线 exhaustion: an extreme bar followed by a reversal candle.

    exh_long  = current low == rolling-min(low, w) AND close > open (reversal up)
    exh_short = current high == rolling-max(high, w) AND close < open (reversal down)
    """
    out = pd.DataFrame(index=df.index)
    w = cfg.exh_window
    high, low, close, open_ = df["high"], df["low"], df["close"], df["open"]
    roll_low = low.rolling(w).min()
    roll_high = high.rolling(w).max()
    # use small epsilon so the "==" is robust to float rounding
    out["exh_long"] = (low <= roll_low + 1e-9) & (close > open_)
    out["exh_short"] = (high >= roll_high - 1e-9) & (close < open_)
    return out


def volume_confirm(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Current volume > rolling mean(volume, window)."""
    return df["volume"] > df["volume"].rolling(window).mean()


# ----------------------- full indicator stack -----------------------

def _align_higher_tf(df_main: pd.DataFrame, df_higher: pd.DataFrame, cfg: KineticConfig) -> pd.Series:
    """Align a higher-TF trend signal onto the main bars using close_time searchsorted.

    For each main bar, find the latest higher-TF bar whose close_time <= main bar's open_time.
    This guarantees we only use higher-TF bars that have ALREADY CLOSED before the main
    bar opens (no look-ahead).

    Returns: pd.Series of int (1 = higher TF bullish, -1 = bearish, 0 = no data)
    """
    ot_main = df_main["open_time"].values.astype("datetime64[ms]").astype("int64") if df_main["open_time"].dtype == "datetime64[ns]" else df_main["open_time"].values
    ct_high = df_higher["close_time"].values.astype("datetime64[ms]").astype("int64") if df_higher["close_time"].dtype == "datetime64[ns]" else df_higher["close_time"].values
    # Determine higher-TF direction: close vs ema52
    ema_high = ema(df_higher["close"], cfg.ema_period)
    above = (df_higher["close"].values > ema_high.values).astype(int)
    dir_arr = np.where(above == 1, 1, -1)

    # searchsorted: rightmost higher-TF bar whose close_time <= main open_time
    idx = np.searchsorted(ct_high, ot_main, side="right") - 1
    out = np.zeros(len(df_main), dtype=int)
    valid = idx >= 0
    out[valid] = dir_arr[idx[valid]]
    return pd.Series(out, index=df_main.index)


def compute_all(df_main: pd.DataFrame, df_higher: Optional[pd.DataFrame] = None, cfg: Optional[KineticConfig] = None) -> pd.DataFrame:
    """Compute all spec-required indicators on the main timeframe.

    Outputs columns: price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short,
                     ema52, dif, dea, hist, zero_axis, hist_turn, hist_sign,
                     tf_dir, concordance
    """
    if cfg is None:
        cfg = KineticConfig()
    df = df_main.copy()

    z = zero_axis_pattern(df, cfg)
    for c in z.columns:
        df[c] = z[c]

    ex = exhaustion_pattern(df, cfg)
    df["exh_long"] = ex["exh_long"]
    df["exh_short"] = ex["exh_short"]

    df["adx"] = compute_adx(df, cfg.adx_period)
    df["vol_confirm"] = volume_confirm(df, cfg.vol_ma_window)

    # Multi-TF concordance
    if df_higher is not None and cfg.tf_concordance_need and "1d" in cfg.tf_concordance_intervals:
        df["tf_dir"] = _align_higher_tf(df, df_higher, cfg)
        df["concordance"] = df["tf_dir"] != 0
    else:
        df["tf_dir"] = 0
        df["concordance"] = True

    return df


# ----------------------- in-sample calibration -----------------------

def calibrate_thresholds(df_in: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """Calibrate price_dev_threshold (25th pct of |price_dev|)
    and dif_zero_min_pct (20th pct of |dif_norm|) on in-sample data.
    Returns the same cfg with updated thresholds.
    """
    if "price_dev" not in df_in.columns or "dif_norm" not in df_in.columns:
        return cfg
    pd_abs = df_in["price_dev"].abs().dropna()
    dn_abs = df_in["dif_norm"].abs().dropna()
    if len(pd_abs) > 20:
        cfg.price_dev_threshold = float(np.percentile(pd_abs, 25))
    if len(dn_abs) > 20:
        cfg.dif_zero_min_pct = float(np.percentile(dn_abs, 20))
    return cfg
