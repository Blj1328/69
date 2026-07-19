"""Signal generation with anti-lookahead multi-timeframe concordance.

strict = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
lenient = 归零轴 ∧ 共振
归零轴 = za_price ∧ za_dif ∧ za_macd_turn (conditions 1,2,3 of zero_axis_pattern)
共振   = higher-TF DIF direction agrees (computed via close_time searchsorted alignment)
"""
from __future__ import annotations
from typing import Dict
import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all


def _concordance_aligned(main_df: pd.DataFrame, ht_df: pd.DataFrame, ht_col: str) -> np.ndarray:
    """Align a higher-TF series to main bars using close_time.

    For each main bar at open_time t, use only the last ht bar whose close_time <= t.
    This guarantees we never consume an ht bar that closed after the main bar opened.
    """
    ht_ct = ht_df["close_time"].values
    ht_vals = ht_df[ht_col].values
    main_ot = main_df["open_time"].values
    # index of the last ht bar with close_time <= main open_time
    idx = np.searchsorted(ht_ct, main_ot, side="right") - 1
    aligned = np.zeros(len(main_ot), dtype=float)
    valid = idx >= 0
    aligned[valid] = ht_vals[idx[valid]]
    # NaN -> 0 (treated as no confirmation)
    aligned = np.where(np.isnan(aligned), 0.0, aligned)
    return aligned


def generate_signals(main_df: pd.DataFrame,
                     ht_frames: Dict[str, pd.DataFrame],
                     kcfg: KineticConfig) -> pd.DataFrame:
    """Attach signal / signal_lenient / signal_regime / signal_quality columns.

    main_df: OHLCV with open_time/close_time, indicators already computed.
    ht_frames: {interval: df} higher-TF frames with at least dif + close_time columns.
    """
    df = main_df.copy()
    if "dif" not in df.columns:
        df = compute_all(df, kcfg)

    # --- concordance: higher-TF DIF direction agrees with trade side ---
    concord_long = np.ones(len(df), dtype=bool)
    concord_short = np.ones(len(df), dtype=bool)
    if kcfg.tf_concordance_need and kcfg.tf_concordance_intervals:
        for iv in kcfg.tf_concordance_intervals:
            if iv not in ht_frames or ht_frames[iv] is None or len(ht_frames[iv]) == 0:
                # missing ht frame -> cannot confirm
                concord_long[:] = False
                concord_short[:] = False
                continue
            ht = ht_frames[iv]
            if "dif" not in ht.columns:
                ht = compute_all(ht, kcfg)
            aligned_dif = _concordance_aligned(df, ht, "dif")
            concord_long &= (aligned_dif > 0)
            concord_short &= (aligned_dif < 0)
    df["concord_long"] = concord_long
    df["concord_short"] = concord_short

    za_price = df["za_price"].fillna(False).values
    za_dif = df["za_dif"].fillna(False).values
    turn_long = df["za_macd_turn_long"].fillna(False).values
    turn_short = df["za_macd_turn_short"].fillna(False).values
    exh_long = df["exh_long"].fillna(False).values
    exh_short = df["exh_short"].fillna(False).values
    vol_c = df["vol_confirm"].fillna(False).values
    vol_entry = df["vol_entry_confirm"].fillna(False).values if "vol_entry_confirm" in df.columns else np.ones(len(df), dtype=bool)

    # 归零轴 (zero axis core) = price ∧ dif ∧ macd-turn
    za_long = za_price & za_dif & turn_long
    za_short = za_price & za_dif & turn_short

    # lenient = 归零轴 ∧ 共振
    lenient_long = za_long & concord_long
    lenient_short = za_short & concord_short

    # lenient_vol = lenient ∧ entry-volume-confirm (Round-2 hypothesis)
    lenient_vol_long = lenient_long & vol_entry
    lenient_vol_short = lenient_short & vol_entry

    # strict = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
    strict_long = za_long & exh_long & vol_c & concord_long
    strict_short = za_short & exh_short & vol_c & concord_short

    signal_lenient = np.where(lenient_long, 1, np.where(lenient_short, -1, 0))
    signal_lenient_vol = np.where(lenient_vol_long, 1, np.where(lenient_vol_short, -1, 0))
    signal_strict = np.where(strict_long, 1, np.where(strict_short, -1, 0))

    df["signal"] = signal_strict.astype(int)
    df["signal_lenient"] = signal_lenient.astype(int)
    df["signal_lenient_vol"] = signal_lenient_vol.astype(int)
    df["signal_regime"] = df["regime"].astype(int)
    df["signal_quality"] = df["signal_quality"].fillna(0.0)
    return df
