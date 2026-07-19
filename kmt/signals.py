"""Signal generation: strict / lenient conditions, concordance alignment.

Condition chains:
    strict   = zero_axis ∧ 0-bar exhaustion ∧ volume-confirm ∧ concordance
    lenient  = zero_axis ∧ concordance

Direction comes from the MACD turn itself:
    HIST neg -> pos  => long candidate
    HIST pos -> neg  => short candidate

Concordance alignment uses np.searchsorted on close_time so that for each
main-TF bar we only use higher-TF bars that have already CLOSED before the
main bar opens. This prevents lookahead bias.
"""

from typing import Dict
import numpy as np
import pandas as pd


def _concordance_aligned(main_df: pd.DataFrame, higher_tf_df: pd.DataFrame) -> pd.Series:
    """Align higher-TF trend onto the main-TF timeline using close_time.

    For each main bar at open_time t_open, we find the last higher-TF bar
    whose close_time <= t_open. That is the most recent fully-closed higher
    bar at the moment the main bar opens — using it cannot leak future info.

    Round 4 (H4-a): trend = sign(close - EMA20(close)) on higher TF, instead
    of sign(close - open) for a single bar. The EMA20 filter is more stable
    (avoids one bearish 1d candle in a bull market wiping out long signals)
    and provides true directional concordance as spec intended.
    """
    ht_close_times = higher_tf_df["close_time"].values
    main_open = main_df["open_time"].values
    idx = np.searchsorted(ht_close_times, main_open, side="right") - 1

    # higher-TF trend via close vs EMA20 (more stable than single-bar sign)
    ht_close = higher_tf_df["close"].values.astype(float)
    ht_ema20 = pd.Series(ht_close).ewm(span=20, adjust=False).mean().values
    trend = np.sign(ht_close - ht_ema20).astype(float)

    aligned = np.full(len(main_df), 0.0)
    valid = idx >= 0
    aligned[valid] = trend[idx[valid]]
    return pd.Series(aligned, index=main_df.index)


def generate_signals(
    df: pd.DataFrame,
    indicators: pd.DataFrame,
    cfg,
    higher_tf_dfs: Dict[str, pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build signal DataFrame.

    Outputs:
        signal            (+1 long / -1 short / 0)  using strict chain
        signal_lenient    (+1 long / -1 short / 0)  using lenient chain
        signal_regime     ('trend' if ADX>25 else 'choppy')
        signal_quality    (int 0..3 quality score)
    """
    n = len(df)
    # zero_axis = cond_price & cond_dif_zero & cond_macd_turn (conditions 1-3)
    zero_axis = (
        indicators["cond_price"]
        & indicators["cond_dif_zero"]
        & indicators["cond_macd_turn"]
    ).fillna(False)

    # direction from MACD turn
    macd_dir = indicators["macd_turn_dir"].fillna(0).astype(int)

    # concordance: align each higher TF and combine
    concordant = pd.Series(True, index=df.index)
    ht_dir = pd.Series(0, index=df.index, dtype=int)
    if cfg.tf_concordance_need and higher_tf_dfs:
        for interval in cfg.tf_concordance_intervals:
            if interval in higher_tf_dfs and higher_tf_dfs[interval] is not None:
                ht_df = higher_tf_dfs[interval]
                if len(ht_df) == 0:
                    continue
                t = _concordance_aligned(df, ht_df).fillna(0).astype(int)
                ht_dir = ht_dir + t
                # concordance just requires a non-zero higher-TF trend
                concordant = concordant & (t != 0)
    ht_dir = np.sign(ht_dir).astype(int)

    # directional filters: Round 4 (H4-a) — strict directional match
    # 做多要求 1d 趋势向上 (ht_dir==1), 做空要求 1d 趋势向下 (ht_dir==-1)
    # 之前的 ht_dir>=0 / ht_dir<=0 是弱过滤 (ht_dir==0 时双向都允许), 等于没过滤
    long_ht_ok = ht_dir == 1
    short_ht_ok = ht_dir == -1

    # long/short zero-axis candidates (with direction from MACD turn)
    long_zero = zero_axis & (macd_dir > 0)
    short_zero = zero_axis & (macd_dir < 0)

    # lenient = zero_axis(directional) ∧ concordance
    long_lenient = long_zero & concordant & long_ht_ok
    short_lenient = short_zero & concordant & short_ht_ok

    # strict = zero_axis(directional) ∧ 0-bar exhaustion ∧ vol_confirm ∧ concordance
    long_strict = long_lenient & indicators["exh_long"].fillna(False) & indicators["vol_confirm"].fillna(False)
    short_strict = short_lenient & indicators["exh_short"].fillna(False) & indicators["vol_confirm"].fillna(False)

    signal = pd.Series(0, index=df.index, dtype=int)
    signal[long_strict] = 1
    signal[short_strict] = -1

    signal_lenient = pd.Series(0, index=df.index, dtype=int)
    signal_lenient[long_lenient] = 1
    signal_lenient[short_lenient] = -1

    # regime
    regime = pd.Series("choppy", index=df.index)
    regime[indicators["adx"].fillna(0) > 25] = "trend"

    # quality (0..3)
    quality = pd.Series(0, index=df.index, dtype=int)
    quality[indicators["vol_confirm"].fillna(False)] += 1
    quality[indicators["adx"].fillna(0) > 25] += 1
    quality[indicators["cond_macd_turn"].fillna(False)] += 1

    out = pd.DataFrame(index=df.index)
    out["signal"] = signal
    out["signal_lenient"] = signal_lenient
    out["signal_regime"] = regime
    out["signal_quality"] = quality
    out["zero_axis"] = zero_axis
    out["macd_turn_dir"] = macd_dir
    out["ht_dir"] = ht_dir
    out["concordant"] = concordant
    return out
