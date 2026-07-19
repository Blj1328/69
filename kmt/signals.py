"""Signal generation: combine zero-axis, concordance, exhaustion, volume filters.

Condition chains (per spec):
  strict  = zero_axis ∧ exhaustion(0号K线) ∧ volume ∧ concordance
  lenient = zero_axis ∧ concordance

Direction is derived from the MACD HIST turn sign within the zero_axis pattern:
  bullish turn (HIST neg -> pos) -> long signal
  bearish turn (HIST pos -> neg) -> short signal

Outputs columns: signal, signal_lenient, signal_strict, signal_regime, signal_quality
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all


def _direction_from_turn(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """Determine signal direction from MACD HIST turn (already detected as hist_turn).
    bullish: hist_sign now positive (was negative w bars ago)
    bearish: hist_sign now negative (was positive w bars ago)
    """
    sign = df["hist_sign"].values
    w = cfg.macd_turn_window
    sign_w_ago = np.zeros_like(sign)
    sign_w_ago[w:] = sign[:-w]
    turn = df["hist_turn"].values
    bull = turn & (sign > 0)
    bear = turn & (sign < 0)
    out = pd.DataFrame(index=df.index)
    out["bullish_turn"] = bull
    out["bearish_turn"] = bear
    return out


def generate_signals(df_4h: pd.DataFrame, df_1d: Optional[pd.DataFrame] = None,
                     cfg: Optional[KineticConfig] = None, mode: str = "lenient") -> pd.DataFrame:
    """Append signal columns to df_4h.

    mode: 'lenient' (default, baseline) or 'strict'.
    """
    if cfg is None:
        cfg = KineticConfig()
    df = compute_all(df_4h, df_1d, cfg)

    turn_df = _direction_from_turn(df, cfg)
    df["bullish_turn"] = turn_df["bullish_turn"]
    df["bearish_turn"] = turn_df["bearish_turn"]

    za = df["zero_axis"].values
    conc = df["concordance"].values
    bull = df["bullish_turn"].values
    bear = df["bearish_turn"].values

    # Lenient chain
    long_lenient = za & bull & conc
    short_lenient = za & bear & conc

    # Strict chain (additionally requires exhaustion + volume confirmation)
    exh_long = df["exh_long"].values
    exh_short = df["exh_short"].values
    vol = df["vol_confirm"].values
    long_strict = za & bull & conc & exh_long & vol
    short_strict = za & bear & conc & exh_short & vol

    # Trigger semantics: only fire on the FIRST bar of a new signal sequence.
    # Without this, bull_turn stays True for ~macd_turn_window bars after each
    # HIST sign flip, causing signal clustering and rapid re-entries after stops.
    def _trigger(mask: np.ndarray) -> np.ndarray:
        prev = np.zeros_like(mask, dtype=bool)
        prev[1:] = mask[:-1]
        return mask & ~prev

    long_lenient_t = _trigger(long_lenient)
    short_lenient_t = _trigger(short_lenient)
    long_strict_t = _trigger(long_strict)
    short_strict_t = _trigger(short_strict)

    signal_lenient = np.where(long_lenient_t, 1, np.where(short_lenient_t, -1, 0))
    signal_strict = np.where(long_strict_t, 1, np.where(short_strict_t, -1, 0))

    df["signal_lenient"] = signal_lenient
    df["signal_strict"] = signal_strict
    df["signal"] = signal_strict if mode == "strict" else signal_lenient

    # Regime classification
    df["signal_regime"] = np.where(df["adx"].values > 25, "trend", "range")

    # Quality score: ADX strength + concordance (0..2)
    df["signal_quality"] = ((df["adx"].values > 25).astype(int) + df["concordance"].astype(int))

    return df
