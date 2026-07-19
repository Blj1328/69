"""KMT kinetic indicators: zero-axis pattern, exhaustion, calibration.

compute_all produces: price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short
(+ intermediate: ema52, dif, dea, hist).

zero_axis_pattern implements 4 conditions:
  1. price dev from EMA52 < price_dev_threshold
  2. |dif| < max(dif_zero_min_pct * price, dif_zero_atr_mult * atr)
  3. MACD HIST sign-change (neg->pos for long, pos->neg for short) within macd_turn_window
  4. multi-TF concordance (passed in as concordance_long/short series)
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
    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # ATR / ADX
    atr_period: int = 14
    adx_period: int = 14
    # Volume confirm
    vol_ma_period: int = 20
    vol_mult: float = 1.2
    # 0号K线 structural baseline (Song Jianyi)
    zero_k_lookback: int = 3
    zero_k_confirm_bars: int = 3  # min consecutive new-high/low bars before 0号K线


# ---------- primitives ----------

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _macd(close: pd.Series, fast: int, slow: int, signal: int):
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    dif = ema_fast - ema_slow
    dea = _ema(dif, signal)
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def _adx(df: pd.DataFrame, period: int) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)
    atr = _atr(df, period).replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(span=period, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(span=period, adjust=False).mean() / atr
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100.0
    adx = dx.ewm(span=period, adjust=False).mean()
    return adx


def _hist_turn(hist_values: np.ndarray, window: int):
    """Vectorized detection of HIST sign changes in last `window` bars.

    Returns (long_turn, short_turn) boolean arrays.
    long_turn[i]  = exists j in [i-window+1, i] with sign[j-1] < 0 and sign[j] > 0
    short_turn[i] = exists j in [i-window+1, i] with sign[j-1] > 0 and sign[j] < 0
    """
    n = len(hist_values)
    sign = np.sign(hist_values)
    long_change = np.zeros(n, dtype=bool)
    short_change = np.zeros(n, dtype=bool)
    if n >= 2:
        sign_prev = sign[:-1]
        sign_curr = sign[1:]
        long_strict = (sign_prev < 0) & (sign_curr > 0)
        short_strict = (sign_prev > 0) & (sign_curr < 0)
        long_change[1:] = long_strict
        short_change[1:] = short_strict
    long_turn = pd.Series(long_change).rolling(window=window, min_periods=1).max().fillna(0).astype(bool).values
    short_turn = pd.Series(short_change).rolling(window=window, min_periods=1).max().fillna(0).astype(bool).values
    return long_turn, short_turn


# ---------- main compute ----------

def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Compute all kinetic indicator columns. Idempotent: skips if already computed."""
    out = df.copy()
    close = out["close"]

    if "ema52" not in out.columns:
        out["ema52"] = _ema(close, cfg.ema_period)

    if "price_dev" not in out.columns:
        ema = out["ema52"]
        out["price_dev"] = (close - ema).abs() / ema.replace(0, np.nan)

    if "dif" not in out.columns:
        dif, dea, hist = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
        out["dif"] = dif
        out["dea"] = dea
        out["hist"] = hist

    if "dif_norm" not in out.columns:
        out["dif_norm"] = out["dif"].abs() / close.replace(0, np.nan)

    if "atr" not in out.columns:
        out["atr"] = _atr(out, cfg.atr_period)

    if "adx" not in out.columns:
        out["adx"] = _adx(out, cfg.adx_period)

    if "vol_confirm" not in out.columns:
        vol_ma = out["volume"].rolling(cfg.vol_ma_period, min_periods=1).mean()
        out["vol_confirm"] = out["volume"] > vol_ma * cfg.vol_mult

    if "exh_long" not in out.columns or "exh_short" not in out.columns:
        low = out["low"]
        high = out["high"]
        roll_low = low.rolling(cfg.exh_window, min_periods=1).min()
        roll_high = high.rolling(cfg.exh_window, min_periods=1).max()
        atr = out["atr"].replace(0, np.nan)
        # near_low: current low within 0.3 ATR of the window low
        near_low = ((low - roll_low).abs() / atr) < 0.3
        near_high = ((high - roll_high).abs() / atr) < 0.3
        hist_pos_turn = (out["hist"] > 0) & (out["hist"].shift(1) <= 0)
        hist_neg_turn = (out["hist"] < 0) & (out["hist"].shift(1) >= 0)
        out["exh_long"] = near_low & hist_pos_turn
        out["exh_short"] = near_high & hist_neg_turn

    if "kinetic_baseline_long" not in out.columns:
        out = _compute_zero_kinetic_baselines(out, cfg)

    return out


def _compute_zero_kinetic_baselines(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Song Jianyi 0号K线 + 动能底线.

    0号K线 (long)  = bar where high[i] < high[i-1], AFTER >= zero_k_confirm_bars
                     consecutive bars of new highs (high[j] > high[j-1]).
    0号K线 (short) = bar where low[i]  > low[i-1],  AFTER >= zero_k_confirm_bars
                     consecutive bars of new lows (low[j] < low[j-1]).

    动能底线 (long)  = low  of bar (zero_k_idx - zero_k_lookback) = bar 3's low.
    动能底线 (short) = high of bar (zero_k_idx - zero_k_lookback) = bar 3's high.

    Baselines are forward-filled (sticky until next 0号K线).
    """
    n = len(df)
    highs = df["high"].values
    lows = df["low"].values
    cb = cfg.zero_k_confirm_bars
    lb = cfg.zero_k_lookback

    zero_k_long = np.zeros(n, dtype=bool)
    zero_k_short = np.zeros(n, dtype=bool)

    # Precompute run-length of consecutive new-high / new-low bars
    # new_high_run[i] = number of consecutive bars ending at i-1 where high[j] > high[j-1]
    new_high_run = np.zeros(n, dtype=int)
    new_low_run = np.zeros(n, dtype=int)
    for i in range(1, n):
        if highs[i - 1] > highs[i - 2]:
            new_high_run[i] = new_high_run[i - 1] + 1
        else:
            new_high_run[i] = 0
        if lows[i - 1] < lows[i - 2]:
            new_low_run[i] = new_low_run[i - 1] + 1
        else:
            new_low_run[i] = 0

    for i in range(cb + 1, n):
        # Long 0号K线: prior `cb` bars each made new high, current bar fails to make new high
        if highs[i] < highs[i - 1] and new_high_run[i] >= cb:
            zero_k_long[i] = True
        # Short 0号K线: prior `cb` bars each made new low, current bar fails to make new low
        if lows[i] > lows[i - 1] and new_low_run[i] >= cb:
            zero_k_short[i] = True

    # Forward-fill baselines
    baseline_long = np.full(n, np.nan)
    baseline_short = np.full(n, np.nan)
    last_long = np.nan
    last_short = np.nan
    for i in range(n):
        if zero_k_long[i] and i - lb >= 0:
            last_long = lows[i - lb]
        if zero_k_short[i] and i - lb >= 0:
            last_short = highs[i - lb]
        baseline_long[i] = last_long
        baseline_short[i] = last_short

    out = df.copy()
    out["zero_k_long"] = zero_k_long
    out["zero_k_short"] = zero_k_short
    out["kinetic_baseline_long"] = baseline_long
    out["kinetic_baseline_short"] = baseline_short
    return out


# ---------- zero-axis pattern ----------

def zero_axis_pattern(df: pd.DataFrame,
                      cfg: KineticConfig,
                      concordance_long: Optional[pd.Series] = None,
                      concordance_short: Optional[pd.Series] = None) -> pd.Series:
    """Return Series of int: +1 long setup, -1 short setup, 0 none."""
    n = len(df)
    if concordance_long is None:
        concordance_long = pd.Series(True, index=df.index)
    if concordance_short is None:
        concordance_short = pd.Series(True, index=df.index)

    # Condition 1: price dev from EMA52
    cond1 = df["price_dev"] < cfg.price_dev_threshold

    # Condition 2: |dif| < max(min_pct * price, atr_mult * atr)
    dyn_thresh = np.maximum(
        cfg.dif_zero_min_pct * df["close"].values,
        cfg.dif_zero_atr_mult * df["atr"].values,
    )
    cond2 = (df["dif"].abs().values < dyn_thresh)

    # Condition 3: MACD HIST sign change in last `window` bars
    long_turn, short_turn = _hist_turn(df["hist"].values, cfg.macd_turn_window)

    # Condition 4: concordance
    cond4_long = concordance_long.values
    cond4_short = concordance_short.values

    long_setup = (cond1.values & cond2 & long_turn & cond4_long)
    short_setup = (cond1.values & cond2 & short_turn & cond4_short)

    result = np.zeros(n, dtype=int)
    result[long_setup] = 1
    result[short_setup] = -1
    # Both directions (rare) -> cancel
    result[long_setup & short_setup] = 0
    return pd.Series(result, index=df.index, name="zero_axis")


# ---------- calibration ----------

def calibrate_thresholds(df_with_ind: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """Calibrate price_dev_threshold (25th pct) and dif_zero_min_pct (20th pct of dif_norm)
    on in-sample data. Returns a new cfg.
    """
    new_cfg = KineticConfig(**cfg.__dict__)
    if "price_dev" in df_with_ind.columns and len(df_with_ind) > 0:
        pd_25 = df_with_ind["price_dev"].quantile(0.25)
        if pd.notna(pd_25) and pd_25 > 0:
            new_cfg.price_dev_threshold = float(pd_25)
    if "dif_norm" in df_with_ind.columns and len(df_with_ind) > 0:
        dn_20 = df_with_ind["dif_norm"].quantile(0.20)
        if pd.notna(dn_20) and dn_20 > 0:
            new_cfg.dif_zero_min_pct = float(dn_20)
    return new_cfg
