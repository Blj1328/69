"""Signal generation per KMT spec.

Output columns on the main df:
- signal:         strict chain (zero_axis ∧ 0-bar exhaustion ∧ vol_confirm ∧ concordance)
- signal_lenient: zero_axis ∧ concordance
- signal_regime:  +1 (long), -1 (short), 0 (no signal)
- signal_quality: integer quality score for sizing/filtering

Anti-look-ahead:
- _concordance_aligned uses close_time np.searchsorted to only include higher-TF
  bars whose close_time <= main bar's close_time. We then shift by one bar to be
  strict: the higher-TF bar must have closed BEFORE the main bar opens.
  Here, since main bar close_time == main bar end-of-bar, and we trigger entry on
  the next bar's open, this is already non-look-ahead for entry timing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import KineticConfig, _concordance_aligned_dif
from .risk import RiskConfig


def _htf_aligned_dif(main_df: pd.DataFrame, cfg: KineticConfig) -> pd.Series:
    """Return aligned higher-TF DIF for each main bar (no look-ahead)."""
    return _concordance_aligned_dif(main_df["close_time"], cfg)


def generate_signals(df: pd.DataFrame, kcfg: KineticConfig) -> pd.DataFrame:
    """Generate KMT signals. `df` must already have compute_all() columns."""
    out = df.copy()

    # Direction from DIF sign change at zero axis:
    # - if hist just turned pos (neg->pos) AND dif near zero -> long
    # - if hist just turned neg (pos->neg) AND dif near zero -> short
    hist_sign = np.sign(out["hist"])
    hist_turn_dir = hist_sign.diff()  # +1: neg->pos (long), -1: pos->neg (short)

    # Aligned higher-TF DIF sign for directional concordance
    if kcfg.higher_tf_bars and kcfg.tf_concordance_need:
        htf_dif = _htf_aligned_dif(out, kcfg)
        out["htf_dif_aligned"] = htf_dif
        htf_sign = np.sign(htf_dif).fillna(0).astype(int)
    else:
        htf_sign = pd.Series(0, index=out.index, dtype=int)

    # zero_axis already computed in compute_all -> zero_axis column
    zero_axis = out["zero_axis"].fillna(False).astype(bool)

    # Lenient: zero_axis ∧ concordance (htf aligned DIF direction != 0)
    concordance = (htf_sign != 0)
    signal_lenient_long = zero_axis & concordance & (htf_sign > 0)
    signal_lenient_short = zero_axis & concordance & (htf_sign < 0)

    # Strict: zero_axis ∧ 0-bar exhaustion ∧ vol_confirm ∧ concordance
    exh_long = out["exh_long"].fillna(False).astype(bool)
    exh_short = out["exh_short"].fillna(False).astype(bool)
    vol_confirm = out["vol_confirm"].fillna(False).astype(bool)

    signal_strict_long = zero_axis & exh_long & vol_confirm & concordance & (htf_sign > 0)
    signal_strict_short = zero_axis & exh_short & vol_confirm & concordance & (htf_sign < 0)

    # Combine to a single regime signal
    # Long takes priority over short if both fire (rare)
    regime = pd.Series(0, index=out.index, dtype=int)
    regime[signal_strict_short] = -1
    regime[signal_strict_long] = 1

    regime_lenient = pd.Series(0, index=out.index, dtype=int)
    regime_lenient[signal_lenient_short] = -1
    regime_lenient[signal_lenient_long] = 1

    out["signal"] = regime.values
    out["signal_lenient"] = regime_lenient.values

    # Regime label: bull/bear/range based on ADX + DIF
    adx = out["adx"]
    dif = out["dif"]
    regime_label = pd.Series("range", index=out.index)
    regime_label[(adx > 20) & (dif > 0)] = "bull"
    regime_label[(adx > 20) & (dif < 0)] = "bear"
    out["signal_regime"] = regime_label.values

    # Quality score: count of how many strict conditions fire (0-4)
    quality = (
        zero_axis.astype(int)
        + (exh_long | exh_short).astype(int)
        + vol_confirm.astype(int)
        + concordance.astype(int)
    )
    out["signal_quality"] = quality.values

    return out
