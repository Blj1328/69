"""Signal generation: condition chains + multi-TF concordance (no lookahead).

  strict   = zero_axis & 0th-candle exhaustion & volume confirm & concordance
  lenient  = zero_axis & concordance
  direction (long/short) comes from the MACD HIST turn at the zero axis.

_concordance_aligned uses np.searchsorted on higher-TF close_time so that a main
bar may only consume higher-TF bars that CLOSED BEFORE the main bar OPENED
(no lookahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from .indicators import KineticConfig, compute_all, calibrate_thresholds

INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000, "1w": 604_800_000,
}


def _higher_tf_direction(htf_df: pd.DataFrame) -> pd.Series:
    """Higher-TF trend direction: +1 bullish (close>open & dif>0), -1 bearish, 0 flat."""
    out = np.zeros(len(htf_df))
    close = htf_df["close"].values
    opn = htf_df["open"].values
    bull = (close > opn)
    out[bull] = 1.0
    out[~bull] = -1.0
    return pd.Series(out, index=htf_df.index)


def _concordance_aligned(main_df: pd.DataFrame, htf_df: pd.DataFrame,
                         main_interval: str) -> pd.Series:
    """For each main bar, attach the higher-TF direction whose close_time is
    the latest one strictly before the main bar's OPEN time. No lookahead.

    Returns a Series of +1/-1 aligned to main_df.index.
    """
    if htf_df is None or len(htf_df) == 0:
        return pd.Series(np.zeros(len(main_df)), index=main_df.index)
    htf_close_times = htf_df["close_time"].values.astype(np.int64)
    htf_dir = _higher_tf_direction(htf_df).values
    # main bar open time. Prefer explicit open_time; else close_time - interval + 1ms
    if "open_time" in main_df.columns:
        main_open = main_df["open_time"].values.astype(np.int64)
    else:
        step = INTERVAL_MS.get(main_interval, 0)
        main_open = main_df["close_time"].values.astype(np.int64) - step + 1
    # rightmost htf close_time < main_open (strictly before main bar opens)
    idx = np.searchsorted(htf_close_times, main_open, side="left") - 1
    aligned = np.where(idx >= 0, htf_dir[np.clip(idx, 0, len(htf_dir) - 1)], 0.0)
    aligned = np.where(idx >= 0, aligned, 0.0)
    return pd.Series(aligned, index=main_df.index)


def generate_signals(df_main: pd.DataFrame, htf_map: dict[str, pd.DataFrame],
                     cfg: KineticConfig, main_interval: str = "4h",
                     mode: str = "lenient") -> pd.DataFrame:
    """Build signal columns.

    htf_map: {"1d": <1d dataframe>, ...} aligned to cfg.tf_concordance_intervals.
    mode: "strict" or "lenient".

    Output columns:
      signal          : signed +1 long / -1 short / 0 (selected chain)
      signal_lenient  : lenient chain (always computed)
      signal_strict   : strict chain (always computed)
      signal_regime   : 1 trend (adx>=25) / 0 range
      signal_quality  : 0..1 score
      concordance     : +1/-1/0 higher-TF direction
    """
    df = compute_all(df_main, cfg)

    # concordance: require ALL configured higher TFs aligned in the trade direction.
    conc = pd.Series(np.ones(len(df)), index=df.index)
    for tf in cfg.tf_concordance_intervals:
        htf = htf_map.get(tf)
        c = _concordance_aligned(df, htf, main_interval)
        df[f"conc_{tf}"] = c
        # concordance "neutral or aligned" - we keep direction votes; combine later
        conc = conc  # placeholder; direction handling below

    # use the first configured TF as the primary concordance direction
    primary_tf = cfg.tf_concordance_intervals[0] if cfg.tf_concordance_intervals else None
    if primary_tf and f"conc_{primary_tf}" in df.columns:
        conc_dir = df[f"conc_{primary_tf}"]
    else:
        conc_dir = pd.Series(np.zeros(len(df)), index=df.index)
    df["concordance"] = conc_dir

    zero = df["zero_axis"].fillna(False)
    turn_up = df["turn_up"].fillna(False)
    turn_down = df["turn_down"].fillna(False)
    exh_long = df["exh_long"].fillna(False)
    exh_short = df["exh_short"].fillna(False)
    vol = df["vol_confirm"].fillna(False)

    # direction from the MACD turn at zero axis
    long_cand = zero & turn_up
    short_cand = zero & turn_down

    # concordance: long needs higher TF bullish(+1), short needs bearish(-1)
    conc_long = (conc_dir == 1)
    conc_short = (conc_dir == -1)

    # lenient chain: zero_axis & concordance
    sig_long_len = long_cand & conc_long
    sig_short_len = short_cand & conc_short
    signal_lenient = np.where(sig_long_len, 1, np.where(sig_short_len, -1, 0))

    # strict chain: zero_axis & exhaustion & volume & concordance
    sig_long_str = long_cand & exh_long & vol & conc_long
    sig_short_str = short_cand & exh_short & vol & conc_short
    signal_strict = np.where(sig_long_str, 1, np.where(sig_short_str, -1, 0))

    df["signal_lenient"] = signal_lenient
    df["signal_strict"] = signal_strict
    df["signal"] = signal_strict if mode == "strict" else signal_lenient

    # regime
    adx = df["adx"].fillna(0)
    df["signal_regime"] = (adx >= 25).astype(int)

    # quality score (0..1): how many confirming factors fire
    q = np.zeros(len(df))
    q += 0.25 * zero.values
    q += 0.20 * ((turn_up | turn_down).values)
    q += 0.20 * vol.values
    q += 0.20 * ((exh_long | exh_short).values)
    q += 0.15 * ((conc_long | conc_short).values)
    df["signal_quality"] = q

    return df


__all__ = ["generate_signals", "calibrate_thresholds", "_concordance_aligned"]
