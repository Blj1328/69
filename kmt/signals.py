"""Signal generation with condition chains and lookback-safe concordance."""
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import pandas as pd

from .indicators import KineticConfig


def _concordance_aligned(
    main_df: pd.DataFrame,
    higher_dfs: Optional[Dict[str, pd.DataFrame]],
    cfg: KineticConfig,
):
    """Lookback-safe multi-timeframe concordance.

    For each main bar, find the most recent higher-TF bar whose close_time <= main bar close_time
    (i.e., already finalized). Uses np.searchsorted on close_time (ns int64) for alignment.

    Returns (concord_ok: Series[bool], htf_dir: Series[int] (+1 bull, -1 bear, 0 neutral)).
    concord_ok: True if all higher TFs agree on direction (non-zero).
    """
    if not cfg.tf_concordance_need or not higher_dfs:
        return pd.Series(True, index=main_df.index), pd.Series(0, index=main_df.index)

    if "close_time" in main_df.columns:
        main_ct = pd.to_datetime(main_df["close_time"])
    else:
        main_ct = pd.to_datetime(main_df.index)
    # Convert to int64 in same unit (us for tz-aware in pandas 2.x) for searchsorted.
    # tz-aware .astype('int64') works and gives consistent UTC-based ints.
    main_ns = main_ct.astype("int64").values

    htf_dir = pd.Series(np.nan, index=main_df.index, dtype=float)

    first = True
    for tf_key, htf in higher_dfs.items():
        if htf is None or htf.empty:
            continue
        if "close_time" in htf.columns:
            htf_ct = pd.to_datetime(htf["close_time"])
        else:
            htf_ct = pd.to_datetime(htf.index)
        if "dif" not in htf.columns:
            continue
        htf_dif = htf["dif"].values
        order = np.argsort(htf_ct.values)
        # Use SAME conversion as main_ct to keep units consistent.
        sorted_ct_ns = htf_ct.astype("int64").values[order]
        sorted_dif = htf_dif[order]

        idx = np.searchsorted(sorted_ct_ns, main_ns, side="right") - 1
        valid = idx >= 0
        safe_idx = np.clip(idx, 0, len(sorted_dif) - 1)
        aligned_dif = np.where(valid, sorted_dif[safe_idx], np.nan)
        aligned_sign = np.sign(aligned_dif)

        cur = pd.Series(aligned_sign, index=main_df.index, dtype=float)
        if first:
            htf_dir = cur
            first = False
        else:
            # agreement: keep sign if matches, else 0 (NaN disagreements -> 0)
            agree = (htf_dir == cur) & (~htf_dir.isna()) & (~cur.isna())
            htf_dir = htf_dir.where(agree, 0.0)

    # concord_ok: direction is +1 or -1 (not NaN, not 0)
    concord_ok = ((htf_dir == 1.0) | (htf_dir == -1.0)).fillna(False)
    # Fill NaN htf_dir with 0 for downstream comparisons
    htf_dir = htf_dir.fillna(0.0)
    return concord_ok, htf_dir


def generate_signals(
    df: pd.DataFrame,
    cfg: KineticConfig,
    higher_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Generate signal/signal_lenient/signal_regime/signal_quality.

    Condition chains:
      strict   = zero_axis AND 0号K线 exhaustion AND vol_confirm AND concordance
      lenient  = zero_axis AND concordance
    Side: +1 long (exh_long / htf_dir>=0), -1 short (exh_short / htf_dir<=0).
    """
    if "zero_axis_base" not in df.columns:
        raise ValueError("call compute_all first (zero_axis_base missing)")

    concord_ok, htf_dir = _concordance_aligned(df, higher_dfs, cfg)
    zero = df["zero_axis_base"].fillna(False)
    vol_ok = df["vol_confirm"].fillna(False)
    exh_long = df["exh_long"].fillna(False)
    exh_short = df["exh_short"].fillna(False)

    # lenient: zero_axis + concordance. Side from htf_dir + zero axis trigger.
    # If htf_dir>=0 -> potential long; if htf_dir<=0 -> potential short.
    long_lenient = zero & (htf_dir >= 0) & concord_ok
    short_lenient = zero & (htf_dir <= 0) & concord_ok

    # strict: also require exhaustion + volume
    long_strict = long_lenient & exh_long & vol_ok
    short_strict = short_lenient & exh_short & vol_ok

    # If both long & short true (rare), prefer exhaustion-side
    both = long_lenient & short_lenient
    long_lenient = long_lenient & ~both
    both_strict = long_strict & short_strict
    long_strict = long_strict & ~both_strict

    signal_strict = pd.Series(0, index=df.index, dtype=int)
    signal_strict[long_strict] = 1
    signal_strict[short_strict] = -1

    signal_lenient = pd.Series(0, index=df.index, dtype=int)
    signal_lenient[long_lenient.fillna(False)] = 1
    signal_lenient[short_lenient.fillna(False)] = -1

    signal_regime = pd.Series(0, index=df.index, dtype=int)
    signal_regime[htf_dir > 0] = 1
    signal_regime[htf_dir < 0] = -1

    # quality: 0..4 (zero + vol + concord + exh)
    quality = (
        zero.astype(int)
        + vol_ok.astype(int)
        + concord_ok.astype(int)
        + (exh_long | exh_short).astype(int)
    )

    df = df.copy()
    df["signal"] = signal_strict
    df["signal_lenient"] = signal_lenient
    df["signal_regime"] = signal_regime
    df["signal_quality"] = quality
    df["htf_dir"] = htf_dir
    return df
