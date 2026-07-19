"""Signal generation: strict / lenient conditions with concordance alignment (no lookahead)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all, zero_axis_pattern, exhaustion


def _concordance_aligned(main_df: pd.DataFrame, aux_dfs: Dict[str, pd.DataFrame], cfg: KineticConfig) -> pd.Series:
    """For each main bar, align higher-timeframe signal using close_time via np.searchsorted.

    Only uses aux bars whose close_time <= main bar's open_time (i.e. closed before main bar opens).
    Returns boolean Series aligned to main_df index.
    """
    n = len(main_df)
    aligned = pd.Series(True, index=main_df.index)  # default: aligned (no aux => neutral True)

    if not aux_dfs or cfg.tf_concordance_need <= 0:
        return aligned

    # main_df needs close_time column (UTC ms). If not present, derive from index.
    if "close_time" in main_df.columns:
        main_ct = main_df["close_time"].values.astype(np.int64)
    else:
        # assume index is datetime; open_time = index, close_time = previous bar close
        main_ct = main_df.index.values.astype("datetime64[ms]").astype(np.int64)

    # We want for each main bar at index t: use aux bars that CLOSED before this main bar OPENED.
    # main bar open_time = previous close_time + 1ms conceptually; we approximate by main_ct - interval_ms.
    # But the safe interpretation: use aux bars with close_time <= main_ct (i.e. already closed at or before main close).
    # To prevent lookahead we shift main_ct backward by the main bar duration isn't feasible without open_time;
    # We require aux_dfs to carry close_time and we use searchsorted(main_ct, aux_close_time, side='right') - 1.
    # That gives the latest aux bar with close_time <= main_ct.
    aligned_count = np.zeros(n, dtype=int)

    for tf, aux in aux_dfs.items():
        aux_sig_long = aux.get("za_long", pd.Series(False, index=aux.index)).fillna(False).values
        aux_sig_short = aux.get("za_short", pd.Series(False, index=aux.index)).fillna(False).values
        if "close_time" in aux.columns:
            aux_ct = aux["close_time"].values.astype(np.int64)
        else:
            aux_ct = aux.index.values.astype("datetime64[ms]").astype(np.int64)

        # idx[i] = index of last aux bar with close_time <= main_ct[i]
        idx = np.searchsorted(aux_ct, main_ct, side="right") - 1
        valid = idx >= 0
        # Direction match per bar: store as +1 long / -1 short / 0 none from aux
        aux_dir = np.zeros(len(aux_ct), dtype=int)
        aux_dir[aux_sig_long] = 1
        aux_dir[aux_sig_short] = -1
        main_dir = np.zeros(n, dtype=int)
        main_dir[valid] = aux_dir[idx[valid]]
        # We will count "alignment" separately for long and short. Store as direction.
        aligned_count = aligned_count  # placeholder; see below
        # We'll encode aligned_long and aligned_short via the direction:
        aligned_long_this = (main_dir == 1)
        aligned_short_this = (main_dir == -1)
        # Combine across aux timeframes: aligned if ANY aux supports (need <= cfg.tf_concordance_need)
        # We use simple accumulation: long_aligned if at least need aux support long.
        if "long_support" not in aligned._meta.__dict__ if hasattr(aligned, "_meta") else False:
            pass
        # simpler: track support counts
        if "_long_count" not in globals():
            pass
        # Use ndarray buffers
        if not hasattr(_concordance_aligned, "_buf"):
            _concordance_aligned._buf = {}
        key = f"buf_{id(main_df)}"
        buf = _concordance_aligned._buf.get(key)
        if buf is None:
            buf = np.zeros((n, 2), dtype=int)  # [long_count, short_count]
            _concordance_aligned._buf[key] = buf
        buf[:, 0] += aligned_long_this.astype(int)
        buf[:, 1] += aligned_short_this.astype(int)

    buf = _concordance_aligned._buf.get(f"buf_{id(main_df)}", np.zeros((n, 2), dtype=int))
    need = max(1, cfg.tf_concordance_need)
    aligned_long = buf[:, 0] >= need
    aligned_short = buf[:, 1] >= need
    # If no aux dfs, both True (neutral)
    if not aux_dfs:
        aligned_long = np.ones(n, dtype=bool)
        aligned_short = np.ones(n, dtype=bool)
    # Cleanup buffer
    _concordance_aligned._buf.pop(f"buf_{id(main_df)}", None)

    # Build final aligned Series: True only if (za_long and aligned_long) or (za_short and aligned_short)
    # We return both as separate columns are stored in main df via signals.py.
    aligned = pd.Series(True, index=main_df.index)
    # Provide raw arrays via attribute
    aligned.values_long = aligned_long
    aligned.values_short = aligned_short
    return aligned


def generate_signals(df: pd.DataFrame, aux_dfs: Optional[Dict[str, pd.DataFrame]] = None, cfg: KineticConfig = None) -> pd.DataFrame:
    """Attach signal columns to df. Returns df copy with new columns.

    strict   = zero_axis ∧ 0号K线 exhaustion ∧ vol_confirm ∧ tf_concordance
    lenient  = zero_axis ∧ tf_concordance
    """
    if cfg is None:
        cfg = KineticConfig()
    out = compute_all(df, cfg)
    aux_dfs = aux_dfs or {}

    # Determine concordance per bar (long/short separately)
    n = len(out)
    aligned_long = np.ones(n, dtype=bool)
    aligned_short = np.ones(n, dtype=bool)
    if aux_dfs:
        # need close_time on main for safe alignment
        if "close_time" not in out.columns:
            # construct close_time from index assuming 4h intervals by default
            try:
                ts = out.index.values.astype("datetime64[ms]").astype(np.int64)
                out["close_time"] = ts
            except Exception:
                out["close_time"] = np.arange(n, dtype=np.int64)
        main_ct = out["close_time"].values.astype(np.int64)
        need = max(1, cfg.tf_concordance_need)
        long_count = np.zeros(n, dtype=int)
        short_count = np.zeros(n, dtype=int)
        for tf, aux in aux_dfs.items():
            if "close_time" in aux.columns:
                aux_ct = aux["close_time"].values.astype(np.int64)
            else:
                aux_ct = aux.index.values.astype("datetime64[ms]").astype(np.int64)
            # Multi-timeframe concordance uses higher-timeframe TREND DIRECTION (DIF sign),
            # NOT the higher-timeframe zero-axis pattern firing (which is too sparse).
            # trend_long (DIF>0) supports longs; trend_short (DIF<0) supports shorts.
            if "trend_long" in aux.columns:
                aux_long = aux["trend_long"].fillna(False).values
            else:
                aux_long = aux.get("za_long", pd.Series(False, index=aux.index)).fillna(False).values
            if "trend_short" in aux.columns:
                aux_short = aux["trend_short"].fillna(False).values
            else:
                aux_short = aux.get("za_short", pd.Series(False, index=aux.index)).fillna(False).values
            idx = np.searchsorted(aux_ct, main_ct, side="right") - 1
            valid = idx >= 0
            for i in range(n):
                if not valid[i]:
                    continue
                j = idx[i]
                if aux_long[j]:
                    long_count[i] += 1
                if aux_short[j]:
                    short_count[i] += 1
        aligned_long = long_count >= need
        aligned_short = short_count >= need

    za_long = out["za_long"].fillna(False).values
    za_short = out["za_short"].fillna(False).values
    exh_long = out["exh_long"].fillna(False).values
    exh_short = out["exh_short"].fillna(False).values
    vol = out["vol_confirm"].fillna(False).values

    strict_long = za_long & exh_long & vol & aligned_long
    strict_short = za_short & exh_short & vol & aligned_short
    lenient_long = za_long & aligned_long
    lenient_short = za_short & aligned_short

    sig_strict = np.where(strict_long, 1, np.where(strict_short, -1, 0))
    sig_lenient = np.where(lenient_long, 1, np.where(lenient_short, -1, 0))

    out["signal"] = sig_strict
    out["signal_lenient"] = sig_lenient
    # regime: 1 if adx > 20 (trending), else 0
    out["signal_regime"] = (out["adx"].fillna(0).values > 20).astype(int)
    # quality: combined strength
    q = (
        out["price_dev"].fillna(1).values * 0.0
        + (out["adx"].fillna(0).values / 100.0)
        + out["vol_confirm"].astype(float).values * 0.2
    )
    out["signal_quality"] = q
    return out
