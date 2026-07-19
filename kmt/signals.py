"""Trading signals: strict / lenient condition chains.

  strict  = zero_axis ∧ exhaustion(0号K线) ∧ vol_confirm ∧ concordance
  lenient = zero_axis ∧ concordance

Concordance is aligned via np.searchsorted on close_time so that a higher-timeframe
bar is only used AFTER it has closed before the current main bar's open (no look-ahead).
"""
from dataclasses import dataclass
from typing import Optional, Dict
import numpy as np
import pandas as pd

from .indicators import (
    KineticConfig, zero_axis_pattern, compute_all,
)


@dataclass
class SignalConfig:
    strict_mode: bool = True
    lenient_mode: bool = True


def _concordance_aligned(main_df: pd.DataFrame,
                         higher_df: pd.DataFrame,
                         higher_side: str = "long") -> pd.Series:
    """Build a boolean Series on main_df's index saying whether the most recent
    closed higher-TF bar (closed BEFORE main bar's open_time) was aligned.

    higher_side: "long" -> higher bar bullish (close > open); "short" -> bearish.
    main_df must have a `close_time` column (end of bar).
    higher_df must have `open_time` and `close_time` columns.
    """
    # main_df index IS open_time (DataFetcher sets it). close_time is a column.
    if "open_time" in main_df.columns:
        main_open = main_df["open_time"].values.astype("datetime64[ms]").astype("int64")
    elif main_df.index.name == "open_time":
        main_open = main_df.index.values.astype("datetime64[ms]").astype("int64")
    else:
        # fallback: derive from close_time diff (assume uniform bar width)
        delta = main_df["close_time"].diff().bfill()
        main_open = (main_df["close_time"] - delta).astype("int64") // 10**6
        main_open = main_open.values

    h_close_time = higher_df["close_time"].values.astype("datetime64[ms]").astype("int64")
    if "open_time" in higher_df.columns:
        h_open = higher_df["open_time"].values.astype("datetime64[ms]").astype("int64")
    else:
        h_open = higher_df.index.values.astype("datetime64[ms]").astype("int64")
    h_close = higher_df["close"].values
    h_open_price = higher_df["open"].values

    # For each main bar open time, find the largest h_close_time <= main_open
    # np.searchsorted on h_close_time (sorted ascending) - returns insertion index
    order = np.searchsorted(h_close_time, main_open, side="right") - 1
    out = np.zeros(len(main_open), dtype=bool)
    for i, idx in enumerate(order):
        if idx < 0 or idx >= len(h_open):
            continue
        # The higher bar's close_time must be <= main_open (already guaranteed by searchsorted)
        # and its close_time must be > its own open_time (valid bar)
        if h_close_time[idx] <= main_open[i] and h_close_time[idx] > h_open[idx]:
            if higher_side == "long":
                out[i] = h_close[idx] > h_open_price[idx]
            else:
                out[i] = h_close[idx] < h_open_price[idx]
    return pd.Series(out, index=main_df.index)


def generate_signals(df: pd.DataFrame,
                     cfg: KineticConfig,
                     higher_dfs: Optional[Dict[str, pd.DataFrame]] = None,
                     ) -> pd.DataFrame:
    """Return df with signal / signal_lenient / signal_regime / signal_quality columns.

    signal = +1 long, -1 short, 0 none (strict)
    signal_lenient = +1/-1/0 (lenient chain)
    signal_regime = "up" / "down" / "range" based on EMA52 slope & ADX
    signal_quality = 0..3 integer score (used for diagnostics)
    """
    feats = compute_all(df, cfg)

    # Concordance (multi-TF)
    if cfg.tf_concordance_need and higher_dfs:
        conc_long = pd.Series(True, index=df.index)
        conc_short = pd.Series(True, index=df.index)
        for _, hdf in higher_dfs.items():
            cl = _concordance_aligned(df, hdf, "long")
            cs = _concordance_aligned(df, hdf, "short")
            conc_long = conc_long & cl.reindex(df.index).fillna(False)
            conc_short = conc_short & cs.reindex(df.index).fillna(False)
    else:
        conc_long = pd.Series(True, index=df.index)
        conc_short = pd.Series(True, index=df.index)

    za_long, za_short = zero_axis_pattern(df, cfg,
                                          concordance_long=conc_long,
                                          concordance_short=conc_short)

    # Strict chain: zero_axis ∧ exhaustion ∧ vol_confirm ∧ concordance
    strict_long = za_long & feats["exh_long"].fillna(False) & feats["vol_confirm"].fillna(False).astype(bool)
    strict_short = za_short & feats["exh_short"].fillna(False) & feats["vol_confirm"].fillna(False).astype(bool)

    # Lenient chain: zero_axis ∧ concordance (already baked into za_long/za_short)
    lenient_long = za_long
    lenient_short = za_short

    signal = np.where(strict_long, 1, np.where(strict_short, -1, 0))
    signal_lenient = np.where(lenient_long, 1, np.where(lenient_short, -1, 0))

    # Regime: based on EMA52 slope & ADX
    close = df["close"]
    ema52 = close.ewm(span=cfg.ema_period, adjust=False, min_periods=cfg.ema_period).mean()
    slope = ema52.diff(5) / ema52.shift(5).replace(0, np.nan)
    adx_v = feats["adx"].fillna(0)
    regime = np.where((slope > 0.001) & (adx_v > 20), "up",
                      np.where((slope < -0.001) & (adx_v > 20), "down", "range"))

    # Quality: count of conditions met (0..3)
    qual = (za_long.astype(int) + feats["exh_long"].fillna(False).astype(int) +
            feats["vol_confirm"].fillna(False).astype(int))

    out = df.copy()
    out["signal"] = signal
    out["signal_lenient"] = signal_lenient
    out["signal_regime"] = regime
    out["signal_quality"] = qual
    out["atr"] = feats["atr"]
    out["adx"] = feats["adx"]
    out["price_dev"] = feats["price_dev"]
    out["dif_norm"] = feats["dif_norm"]
    return out
