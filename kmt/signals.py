"""KMT signal generation: zero-axis + exhaustion + concordance.

Condition chains (per spec):
  strict   = zero_axis AND 0-bar exhaustion AND vol_confirm AND concordance
             (zero_axis already includes concordance as condition 4)
  lenient  = zero_axis AND concordance (same as zero_axis output)

Concordance is look-ahead-safe: for each main bar we only use higher-TF bars
whose close_time <= main bar's open_time (np.searchsorted on close_time ms).
"""
from typing import Dict
import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all, zero_axis_pattern


def _to_ms(series: pd.Series) -> np.ndarray:
    """Convert datetime64 Series to int64 milliseconds."""
    return series.astype("int64").values // 10**6


def _concordance_aligned(main_df: pd.DataFrame,
                         higher_dfs: Dict[str, pd.DataFrame]) -> Dict[str, tuple]:
    """For each main bar, find the most recent higher-TF bar whose close_time
    <= main bar's open_time. Returns dict {htf_name: (conc_long, conc_short)}.
    """
    n = len(main_df)
    main_open_ms = _to_ms(main_df["open_time"])
    result = {}
    for name, htf in higher_dfs.items():
        if len(htf) == 0:
            cl = pd.Series(False, index=main_df.index)
            cs = pd.Series(False, index=main_df.index)
            result[name] = (cl, cs)
            continue
        htf_close_ms = _to_ms(htf["close_time"])
        order = np.argsort(htf_close_ms)
        sorted_close = htf_close_ms[order]
        idx = np.searchsorted(sorted_close, main_open_ms, side="right") - 1
        orig = np.where(idx >= 0, order[np.clip(idx, 0, len(order) - 1)], -1)

        htf_close = htf["close"].values
        htf_ema = htf["ema52"].values if "ema52" in htf.columns else None
        htf_dif = htf["dif"].values if "dif" in htf.columns else None

        cl_arr = np.zeros(n, dtype=bool)
        cs_arr = np.zeros(n, dtype=bool)
        for i in range(n):
            j = orig[i]
            if j < 0:
                continue
            if htf_ema is not None and htf_dif is not None:
                bull = (htf_close[j] > htf_ema[j]) and (htf_dif[j] > 0)
                bear = (htf_close[j] < htf_ema[j]) and (htf_dif[j] < 0)
                cl_arr[i] = bull
                cs_arr[i] = bear
            else:
                cl_arr[i] = True
                cs_arr[i] = True
        result[name] = (pd.Series(cl_arr, index=main_df.index),
                        pd.Series(cs_arr, index=main_df.index))
    return result


def generate_signals(main_df: pd.DataFrame,
                     higher_dfs: Dict[str, pd.DataFrame],
                     cfg: KineticConfig):
    """Generate signal columns on main_df.

    Returns (df_with_signals, htf_computed_dict).
    """
    df = compute_all(main_df, cfg)
    htf_computed = {}
    for name, htf in higher_dfs.items():
        htf_computed[name] = compute_all(htf.copy(), cfg)

    if cfg.tf_concordance_need and htf_computed:
        conc = _concordance_aligned(df, htf_computed)
        conc_long = pd.Series(True, index=df.index)
        conc_short = pd.Series(True, index=df.index)
        for cl, cs in conc.values():
            conc_long = conc_long & cl
            conc_short = conc_short & cs
    else:
        conc_long = pd.Series(True, index=df.index)
        conc_short = pd.Series(True, index=df.index)

    za = zero_axis_pattern(df, cfg, concordance_long=conc_long, concordance_short=conc_short)

    # strict = zero_axis AND exh AND vol_confirm
    signal = pd.Series(0, index=df.index, dtype=int)
    long_strict = (za == 1) & df["exh_long"] & df["vol_confirm"]
    short_strict = (za == -1) & df["exh_short"] & df["vol_confirm"]
    signal[long_strict] = 1
    signal[short_strict] = -1

    # lenient = zero_axis (already includes concordance)
    signal_lenient = pd.Series(0, index=df.index, dtype=int)
    signal_lenient[za == 1] = 1
    signal_lenient[za == -1] = -1

    df["signal"] = signal
    df["signal_lenient"] = signal_lenient

    # Regime: trend classification
    df["signal_regime"] = "range"
    df.loc[(df["adx"] > 20) & (df["close"] > df["ema52"]), "signal_regime"] = "bull"
    df.loc[(df["adx"] > 20) & (df["close"] < df["ema52"]), "signal_regime"] = "bear"

    # Quality: 0-3 score (vol confirm + strong adx + tight price dev)
    quality = pd.Series(0, index=df.index, dtype=int)
    quality = quality + df["vol_confirm"].astype(int)
    quality = quality + (df["adx"] > 25).astype(int)
    quality = quality + (df["price_dev"] < cfg.price_dev_threshold * 0.5).astype(int)
    df["signal_quality"] = quality

    return df, htf_computed
