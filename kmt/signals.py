"""Signal generation with multi-timeframe concordance (lookahead-safe).

Signal chains:
    strict   = zero_axis ∧ 0号K线 exhaustion ∧ volume ∧ concordance
    lenient  = zero_axis ∧ concordance

_concordance_aligned uses np.searchsorted on HTF close_time so only
already-closed HTF bars are used (prevents lookahead bias).
"""
import numpy as np
import pandas as pd


def _to_ms(series: pd.Series) -> np.ndarray:
    """Datetime series -> int64 milliseconds."""
    return series.astype("int64").values // 10**6


def _concordance_aligned(main_df: pd.DataFrame, htfs, cfg) -> tuple:
    """Multi-timeframe concordance aligned on close_time (lookahead-safe).

    For each main bar, only HTF bars with close_time <= main bar open_time are used.
    Concordance direction = HTF MACD HIST sign (HTF trend proxy).

    Args:
        main_df: main-timeframe DataFrame with computed indicators (incl. hist).
        htfs: list of (interval, df) for higher timeframes; each df has 'hist' & 'close_time'.
        cfg: KineticConfig (uses tf_concordance_need).

    Returns:
        (concord_long, concord_short) boolean Series aligned to main_df.
    """
    n = len(main_df)
    if not cfg.tf_concordance_need or not htfs:
        return pd.Series(True, index=main_df.index), pd.Series(True, index=main_df.index)

    main_open_ms = _to_ms(main_df["open_time"])
    concord_long = np.ones(n, dtype=bool)
    concord_short = np.ones(n, dtype=bool)

    for _, htf_df in htfs:
        if htf_df is None or len(htf_df) == 0 or "hist" not in htf_df:
            continue
        htf_close_ms = _to_ms(htf_df["close_time"])
        htf_hist = htf_df["hist"].values
        # idx[i] = index of latest HTF bar with close_time <= main_open_ms[i]
        idx = np.searchsorted(htf_close_ms, main_open_ms, side="right") - 1
        valid = (idx >= 0) & (idx < len(htf_df))
        this_long = np.zeros(n, dtype=bool)
        this_short = np.zeros(n, dtype=bool)
        for i in range(n):
            if valid[i]:
                h = htf_hist[idx[i]]
                if not np.isnan(h):
                    this_long[i] = h > 0
                    this_short[i] = h < 0
        concord_long &= this_long
        concord_short &= this_short

    return pd.Series(concord_long, index=main_df.index), pd.Series(concord_short, index=main_df.index)


def generate_signals(df: pd.DataFrame, cfg, concord_long=None, concord_short=None) -> pd.DataFrame:
    """Append signal/signal_lenient/signal_regime/signal_quality columns."""
    if concord_long is None:
        concord_long = pd.Series(True, index=df.index)
    if concord_short is None:
        concord_short = pd.Series(True, index=df.index)

    za_long = df.get("za_long", pd.Series(False, index=df.index)).astype(bool).fillna(False)
    za_short = df.get("za_short", pd.Series(False, index=df.index)).astype(bool).fillna(False)
    exh_long = df.get("exh_long", pd.Series(False, index=df.index)).astype(bool).fillna(False)
    exh_short = df.get("exh_short", pd.Series(False, index=df.index)).astype(bool).fillna(False)
    vol = df.get("vol_confirm", pd.Series(False, index=df.index)).astype(bool).fillna(False)
    adx = df.get("adx", pd.Series(0, index=df.index)).fillna(0)
    hist = df.get("hist", pd.Series(0, index=df.index)).fillna(0)

    cl = concord_long.reindex(df.index).fillna(False).astype(bool)
    cs = concord_short.reindex(df.index).fillna(False).astype(bool)

    sig_long_strict = za_long & exh_long & vol & cl
    sig_short_strict = za_short & exh_short & vol & cs
    sig_long_lenient = za_long & cl
    sig_short_lenient = za_short & cs

    signal_strict = pd.Series(0, index=df.index, dtype=int)
    signal_strict[sig_long_strict.fillna(False)] = 1
    signal_strict[sig_short_strict.fillna(False)] = -1

    signal_lenient = pd.Series(0, index=df.index, dtype=int)
    signal_lenient[sig_long_lenient.fillna(False)] = 1
    signal_lenient[sig_short_lenient.fillna(False)] = -1

    regime = pd.Series(0, index=df.index, dtype=int)
    regime[(adx > 25) & (hist > 0)] = 1
    regime[(adx > 25) & (hist < 0)] = -1

    quality = pd.Series(0, index=df.index, dtype=int)
    za_any = (za_long | za_short).fillna(False)
    quality[za_any & vol.fillna(False)] = 1
    quality[za_any & (exh_long | exh_short).fillna(False)] = 2
    quality[za_any & vol.fillna(False) & (exh_long | exh_short).fillna(False)] = 3

    out = df.copy()
    out["signal"] = signal_strict
    out["signal_lenient"] = signal_lenient
    out["signal_regime"] = regime
    out["signal_quality"] = quality
    return out
