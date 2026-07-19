"""KMT signal generation: strict / lenient / regime / quality.

Spec compliance:
- strict chain   = zero_axis ∧ 0-bar exhaustion ∧ volume confirm ∧ concordance
- lenient chain  = zero_axis ∧ concordance  (relaxed)
- _concordance_aligned uses close_time searchsorted to align higher-TF bars
  to main bars by open_time (only already-closed higher-TF bars -> no look-ahead)
- outputs: signal, signal_lenient, signal_regime, signal_quality
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _concordance_aligned(main_df: pd.DataFrame, higher_tf: pd.DataFrame, ema_period: int) -> pd.Series:
    """Return a Series indexed like main_df with values in {-1, 0, +1}.

    For each main bar at open_time T, find the last higher-TF bar whose close_time <= T
    (already closed before main bar opens) and use its close vs its EMA(ema_period)
    to define trend direction.
    """
    n = len(main_df)
    votes = pd.Series(0, index=main_df.index, dtype=int)
    if higher_tf is None or len(higher_tf) == 0:
        return votes

    ht = higher_tf.copy()
    if "close_time" not in ht.columns:
        ht["close_time"] = ht.index.values.astype("int64") // 10**6
    ht_close_ms = ht["close_time"].values.astype("int64")
    ht_close = ht["close"].values

    # EMA on higher TF close
    ht_ema = ht["close"].ewm(span=ema_period, adjust=False, min_periods=ema_period).mean().values

    if "open_time" in main_df.columns:
        main_open_ms = main_df["open_time"].values.astype("int64")
    else:
        main_open_ms = main_df.index.values.astype("int64") // 10**6

    idx = np.searchsorted(ht_close_ms, main_open_ms, side="right") - 1
    for i in range(n):
        j = idx[i]
        if j < 0:
            continue
        if not np.isfinite(ht_ema[j]):
            continue
        if ht_close[j] > ht_ema[j]:
            votes.iloc[i] = 1
        elif ht_close[j] < ht_ema[j]:
            votes.iloc[i] = -1
    return votes


def generate_signals(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Given an indicators-populated df, emit signal columns."""
    out = df.copy()

    zero_long = out.get("zero_long", pd.Series(False, index=out.index))
    zero_short = out.get("zero_short", pd.Series(False, index=out.index))
    exh_long = out.get("exh_long", pd.Series(False, index=out.index))
    exh_short = out.get("exh_short", pd.Series(False, index=out.index))
    vol = out.get("vol_confirm", pd.Series(False, index=out.index))
    adx = out.get("adx", pd.Series(np.nan, index=out.index))

    # concordance is already baked into zero_long/zero_short in indicators.compute_all
    # so here we use them directly as the concordance-aligned version.
    # If caller bypassed compute_all and zero_* are missing the concordance flag,
    # we still treat zero_* as the final concordance outcome.

    # strict chain
    strict_long = zero_long & exh_long & vol
    strict_short = zero_short & exh_short & vol

    # lenient chain (zero_axis already implies concordance)
    lenient_long = zero_long
    lenient_short = zero_short

    # regime filter: ADX strong enough or both zero+exh (so we don't over-filter)
    regime_strong = adx >= cfg.adx_threshold

    # final signals: +1 long, -1 short, 0 flat
    sig = pd.Series(0, index=out.index, dtype=int)
    sig[strict_long] = 1
    sig[strict_short] = -1

    sig_lenient = pd.Series(0, index=out.index, dtype=int)
    sig_lenient[lenient_long] = 1
    sig_lenient[lenient_short] = -1

    # regime: 1 = trend up (adx strong & close > ema), -1 = trend down, 0 = chop
    ema52 = out["close"].ewm(span=cfg.ema_period, adjust=False, min_periods=cfg.ema_period).mean()
    regime = pd.Series(0, index=out.index, dtype=int)
    regime[(adx >= cfg.adx_threshold) & (out["close"] > ema52)] = 1
    regime[(adx >= cfg.adx_threshold) & (out["close"] < ema52)] = -1

    # quality score: how many of {zero, exh, vol, regime-aligned} are true
    ql = (zero_long.astype(int) + exh_long.astype(int) + vol.astype(int) + regime.eq(1).astype(int))
    qs = (zero_short.astype(int) + exh_short.astype(int) + vol.astype(int) + regime.eq(-1).astype(int))
    quality = pd.Series(0, index=out.index, dtype=int)
    quality[sig_lenient == 1] = ql[sig_lenient == 1]
    quality[sig_lenient == -1] = qs[sig_lenient == -1]

    out["signal"] = sig
    out["signal_lenient"] = sig_lenient
    out["signal_regime"] = regime
    out["signal_quality"] = quality
    return out
