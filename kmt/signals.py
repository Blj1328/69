"""Signal generation: strict/lenient, concordance alignment (no lookahead)."""
import numpy as np
import pandas as pd


def _to_ms(ts_series: pd.Series) -> np.ndarray:
    """Convert datetime Series to int64 ms epoch."""
    return ts_series.astype("int64").values // 10 ** 6


def _concordance_aligned(main_df: pd.DataFrame, higher_df: pd.DataFrame) -> pd.Series:
    """For each main bar, find most recent higher TF bar with close_time <= main bar open_time.
    Uses np.searchsorted on higher close_time to prevent lookahead (only higher TF bars that
    have already closed before the main bar opens are used).
    Returns boolean Series: True if higher TF is bullish (close > open)."""
    if higher_df is None or len(higher_df) == 0:
        return pd.Series(True, index=main_df.index)
    h_ct = _to_ms(higher_df["close_time"])
    # sort higher by close_time just in case
    order = np.argsort(h_ct)
    h_ct = h_ct[order]
    h_open = higher_df["open"].values[order]
    h_close = higher_df["close"].values[order]
    m_open_ms = _to_ms(main_df["open_time"])
    # for each main bar, rightmost higher bar with close_time <= m_open_ms
    idx = np.searchsorted(h_ct, m_open_ms, side="right") - 1
    aligned = np.empty(len(main_df), dtype=object)
    aligned[:] = None
    valid = idx >= 0
    # bullish if close > open on the higher TF
    bull = np.where(valid, h_close[idx] > h_open[idx], False)
    return pd.Series(bull, index=main_df.index)


def compute_signals(df: pd.DataFrame, kcfg, higher_dfs: dict = None) -> pd.DataFrame:
    """Add signal columns to df.
    strict   = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
    lenient  = 归零轴 ∧ 共振
    Output: signal, signal_lenient, signal_strict, signal_regime, signal_quality
    """
    df = df.copy()
    # concordance (multi-TF, each higher TF must be aligned bull for long, bear for short)
    if kcfg.tf_concordance_need and higher_dfs:
        # For long: all higher TFs bullish; for short: all higher TFs bearish
        bull_concord = pd.Series(True, index=df.index)
        bear_concord = pd.Series(True, index=df.index)
        for tf, hdf in higher_dfs.items():
            if hdf is None or len(hdf) == 0:
                continue
            aligned_bull = _concordance_aligned(df, hdf)
            bull_concord = bull_concord & aligned_bull
            bear_concord = bear_concord & (~aligned_bull)
        df["concord_bull"] = bull_concord.fillna(False)
        df["concord_bear"] = bear_concord.fillna(False)
    else:
        df["concord_bull"] = True
        df["concord_bear"] = True

    # zero_axis includes concord (spec: lenient = 归零轴 ∧ 共振)
    df["zero_axis_long_full"] = df["zero_axis_long"] & df["concord_bull"]
    df["zero_axis_short_full"] = df["zero_axis_short"] & df["concord_bear"]

    # signal_regime: based on EMA52 slope
    df["signal_regime"] = np.where(df["ema52"] > df["ema52"].shift(1), "bull", "bear")
    # signal_quality: ADX + vol_confirm
    df["signal_quality"] = ((df["adx"] > 20) & df["vol_confirm"]).astype(int)

    # strict: zero_axis ∧ exh ∧ vol ∧ concord
    df["signal_long_strict"] = df["zero_axis_long_full"] & df["exh_long"] & df["vol_confirm"]
    df["signal_short_strict"] = df["zero_axis_short_full"] & df["exh_short"] & df["vol_confirm"]
    # lenient: zero_axis ∧ concord
    df["signal_long_lenient"] = df["zero_axis_long_full"]
    df["signal_short_lenient"] = df["zero_axis_short_full"]

    # H1 (round 1): lenient + HIST kinetic continuation confirm
    # Long : HIST[i] > 0 and HIST[i] > HIST[i-1] (red bar expanding = momentum continuing)
    # Short: HIST[i] < 0 and HIST[i] < HIST[i-1] (green bar expanding in abs)
    hist = df["hist"]
    prev_hist = hist.shift(1)
    long_hist_ok = (hist > 0) & (hist > prev_hist)
    short_hist_ok = (hist < 0) & (hist < prev_hist)
    df["signal_long_lenient_histconfirm"] = df["signal_long_lenient"] & long_hist_ok
    df["signal_short_lenient_histconfirm"] = df["signal_short_lenient"] & short_hist_ok

    # combined signal columns
    sig_strict = pd.Series(0, index=df.index, dtype=int)
    sig_strict[df["signal_long_strict"]] = 1
    sig_strict[df["signal_short_strict"]] = -1
    sig_lenient = pd.Series(0, index=df.index, dtype=int)
    sig_lenient[df["signal_long_lenient"]] = 1
    sig_lenient[df["signal_short_lenient"]] = -1
    sig_lenient_hc = pd.Series(0, index=df.index, dtype=int)
    sig_lenient_hc[df["signal_long_lenient_histconfirm"]] = 1
    sig_lenient_hc[df["signal_short_lenient_histconfirm"]] = -1
    df["signal_strict"] = sig_strict
    df["signal_lenient"] = sig_lenient
    df["signal_lenient_histconfirm"] = sig_lenient_hc
    df["signal"] = sig_lenient_hc  # H1 becomes default after round 1
    return df
