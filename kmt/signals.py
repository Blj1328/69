"""kmt.signals: strict/lenient signal generation with concordance alignment (no lookahead)."""
import numpy as np
import pandas as pd
from .indicators import (
    KineticConfig, compute_all, zero_axis_pattern, compute_concordance,
    align_higher_floor,
)
from .risk import RiskConfig


def generate_signals(df: pd.DataFrame, higher_dfs: dict, cfg_kinetic: KineticConfig,
                     cfg_risk: RiskConfig = None) -> pd.DataFrame:
    """Generate signals.
    strict   = zero_axis AND 0号K线 exhaustion AND vol_confirm AND concordance
    lenient  = zero_axis AND concordance
    Output columns: signal, signal_lenient, signal_strict, signal_regime, signal_quality,
                    zero_axis, concordance_long, concordance_short
    """
    df = compute_all(df, cfg_kinetic)
    concordance_long, concordance_short, trend = compute_concordance(df, higher_dfs, cfg_kinetic)

    # Override 4h kinetic floor with aligned 1d floor if available.
    # The theory's 0号K线/动能底线 is a daily-chart pattern; on 4h it updates too frequently.
    # Using the 1d floor (lookback=3 days) gives the inertia the theory intends.
    for tf, h_df in (higher_dfs or {}).items():
        if tf == '1d' and h_df is not None and len(h_df) > 0:
            kf_long, kf_short = align_higher_floor(df, h_df, cfg_kinetic)
            df['kinetic_floor_long'] = kf_long
            df['kinetic_floor_short'] = kf_short
            break

    zero_axis, za_long, za_short, price_dev, dif_norm, atr = zero_axis_pattern(
        df, cfg_kinetic, concordance_long=concordance_long, concordance_short=concordance_short,
    )

    # Lenient: zero_axis AND concordance (direction embedded)
    long_lenient = za_long
    short_lenient = za_short

    # Strict: zero_axis AND exhaustion AND vol_confirm AND concordance
    #   long strict needs oversold exhaustion (exh_long True) at the long signal
    #   short strict needs overbought exhaustion (exh_short True) at the short signal
    long_strict = long_lenient & df['exh_long'] & df['vol_confirm']
    short_strict = short_lenient & df['exh_short'] & df['vol_confirm']

    signal = pd.Series(0, index=df.index, dtype=int)
    signal[long_lenient] = 1
    signal[short_lenient] = -1
    signal_lenient = signal.copy()

    signal_strict = pd.Series(0, index=df.index, dtype=int)
    signal_strict[long_strict] = 1
    signal_strict[short_strict] = -1

    signal_regime = trend
    # Quality: ADX strength + concordance + volume (0-100)
    adx_norm = df['adx'].fillna(0).clip(0, 100) / 100.0
    conc_strength = concordance_long.astype(int) + concordance_short.astype(int)  # 1 where aligned
    signal_quality = (adx_norm * 50 + conc_strength * 30 + df['vol_confirm'].astype(int) * 20).clip(0, 100)

    df['signal'] = signal
    df['signal_lenient'] = signal_lenient
    df['signal_strict'] = signal_strict
    df['signal_regime'] = signal_regime
    df['signal_quality'] = signal_quality
    df['zero_axis'] = zero_axis
    df['zero_axis_long'] = za_long
    df['zero_axis_short'] = za_short
    df['concordance_long'] = concordance_long
    df['concordance_short'] = concordance_short
    return df
