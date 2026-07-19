"""KMT signal generation: strict / lenient / regime / quality.

Strict chain : zero_axis ∧ 0-number-K exhaustion ∧ vol_confirm ∧ concordance
Lenient chain: zero_axis ∧ concordance

Concordance uses np.searchsorted on close_time so only larger-TF bars that
CLOSED BEFORE the main bar's OPEN are used (look-ahead-free).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .indicators import KineticConfig


@dataclass
class SignalConfig:
    require_vol_confirm_strict: bool = True
    quality_window: int = 8


def _concordance_aligned(
    main_df: pd.DataFrame,
    higher_tf_df: pd.DataFrame,
    direction: str = "bull",
) -> pd.Series:
    """Boolean Series aligned to main_df.index.

    For each main bar i (with open_time = main_df.index[i]):
      - find the last higher-TF bar whose close_time <= main bar open_time
      - that higher-TF bar must be trending in `direction`
        (bull: close > open AND dif > 0; bear: close < open AND dif < 0)
    """
    main_open_times = main_df.index.values.astype("int64")  # ns since epoch
    ht_close_times = pd.to_datetime(higher_tf_df["close_time"], unit="ms").values.astype("int64")

    # bull/bear trend on the higher TF using close vs open + DIF sign
    ht_close = higher_tf_df["close"].values
    ht_open = higher_tf_df["open"].values
    ht_dif = higher_tf_df["dif"].values

    if direction == "bull":
        ht_trend = (ht_close > ht_open) & (ht_dif > 0)
    else:
        ht_trend = (ht_close < ht_open) & (ht_dif < 0)
    ht_trend = np.asarray(ht_trend)

    # for each main bar, idx of the last higher-TF close_time <= main_open_time
    idx = np.searchsorted(ht_close_times, main_open_times, side="right") - 1
    out = np.zeros(len(main_df), dtype=bool)
    for i, j in enumerate(idx):
        if j >= 0 and j < len(ht_trend):
            out[i] = bool(ht_trend[j])
    return pd.Series(out, index=main_df.index)


def generate_signals(
    enriched: pd.DataFrame,
    cfg: KineticConfig,
    higher_tf_df: Optional[pd.DataFrame] = None,
    sig_cfg: Optional[SignalConfig] = None,
) -> pd.DataFrame:
    """Append signal columns to enriched DataFrame.

    Outputs: signal (strict), signal_lenient, signal_regime, signal_quality, side, side_lenient
    """
    if sig_cfg is None:
        sig_cfg = SignalConfig()

    za = enriched["zero_axis"].fillna(False)
    exh_long = enriched["exh_long"].fillna(False)
    exh_short = enriched["exh_short"].fillna(False)
    vol = enriched["vol_confirm"].fillna(False)
    turn_dir = enriched["turn_dir"]

    if cfg.tf_concordance_need and higher_tf_df is not None:
        bull_c = _concordance_aligned(enriched, higher_tf_df, "bull")
        bear_c = _concordance_aligned(enriched, higher_tf_df, "bear")
    else:
        bull_c = pd.Series(True, index=enriched.index)
        bear_c = pd.Series(True, index=enriched.index)

    # strict: zero_axis ∧ exhaustion ∧ vol ∧ concordance
    long_strict = za & exh_long & vol & bull_c
    short_strict = za & exh_short & vol & bear_c
    # lenient: zero_axis ∧ concordance
    long_lenient = za & bull_c
    short_lenient = za & bear_c

    side = pd.Series(0, index=enriched.index, dtype=int)
    side[long_strict] = 1
    side[short_strict] = -1

    side_lenient = pd.Series(0, index=enriched.index, dtype=int)
    side_lenient[long_lenient] = 1
    side_lenient[short_lenient] = -1

    signal = (side != 0).astype(int)
    signal_lenient = (side_lenient != 0).astype(int)

    # regime: simple trend filter via EMA52 slope (1 up, -1 down, 0 flat)
    ema52 = enriched["ema52"]
    slope = ema52.diff(sig_cfg.quality_window)
    regime = pd.Series(0, index=enriched.index, dtype=int)
    regime[slope > 0] = 1
    regime[slope < 0] = -1

    # quality: 0..3 score for lenient signals (price_dev tightness + ADX + vol)
    q = pd.Series(0, index=enriched.index, dtype=int)
    pdv_q = (enriched["price_dev"] < cfg.calib_price_dev * 0.6).astype(int)
    adx_q = (enriched["adx"] > 20).astype(int)
    vol_q = vol.astype(int)
    q = (pdv_q + adx_q + vol_q).clip(upper=3)
    signal_quality = q.where(signal_lenient == 1, 0)

    out = enriched.copy()
    out["signal"] = signal
    out["signal_lenient"] = signal_lenient
    out["signal_regime"] = regime
    out["signal_quality"] = signal_quality
    out["side"] = side
    out["side_lenient"] = side_lenient
    return out
