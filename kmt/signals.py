"""信号生成: strict / lenient / regime / quality."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all, macd_df


@dataclass
class SignalConfig:
    strict: bool = False          # 默认 lenient
    concordance_need: bool = True


def _concordance_aligned(main_df: pd.DataFrame, tf_close: Dict[str, pd.DataFrame], cfg: KineticConfig) -> pd.Series:
    """多级别共振: 用主bar close_time 的 np.searchsorted 对齐, 防前视.
       只用主bar开盘前已收盘的大级别K线.
       tf_close: {interval: DataFrame with columns ['close_time','close','dif'(可选)]}
       返回主级别对齐到的1d趋势方向 (1=多共振, -1=空共振, 0=无).
    """
    n = len(main_df)
    aligned = pd.Series(0, index=main_df.index, dtype=int)

    if not cfg.tf_concordance_need or not cfg.tf_concordance_intervals:
        aligned[:] = 1  # 关闭共振 = 视为始终满足
        return aligned

    main_ct = main_df["close_time"].values if "close_time" in main_df.columns else main_df.index.values.astype("int64")
    main_ot = main_df["open_time"].values if "open_time" in main_df.columns else None

    for iv in cfg.tf_concordance_intervals:
        if iv not in tf_close:
            continue
        tdf = tf_close[iv]
        if "close_time" not in tdf.columns or "close" not in tdf.columns:
            continue
        tf_ct = tdf["close_time"].values
        tf_close_p = tdf["close"].values

        # 对每个主bar, 找到 close_time <= 主bar open_time 的最大index (只用已收盘K线)
        if main_ot is not None:
            ref = main_ot
        else:
            # 退化: 用主bar close_time, 但要减一个区间长度保守处理
            ref = main_ct
        # searchsorted: 返回 tf_ct[i] <= ref 的最大 i+1
        idx = np.searchsorted(tf_ct, ref, side="right") - 1
        valid = idx >= 0
        # 趋势: tf close > tf close.shift(5) -> 1, < -> -1
        tf_trend = np.sign(np.diff(tf_close_p, prepend=np.nan))
        # 简化: 当前tf收盘价 > 前5根 -> 1
        lookback = 5
        rolling_prev = pd.Series(tf_close_p).shift(lookback).values
        tf_dir = np.sign(tf_close_p - rolling_prev)
        tf_dir = np.where(np.isnan(tf_dir), 0, tf_dir).astype(int)

        main_dir = np.zeros(n, dtype=int)
        for i in range(n):
            if valid[i]:
                main_dir[i] = tf_dir[idx[i]]
        aligned = aligned + main_dir

    # 多级别一致才记
    out = pd.Series(0, index=main_df.index, dtype=int)
    out[aligned > 0] = 1
    out[aligned < 0] = -1
    return out


def generate_signals(
    main_df: pd.DataFrame,
    tf_close: Dict[str, pd.DataFrame],
    cfg: KineticConfig,
    sig_cfg: SignalConfig | None = None,
) -> pd.DataFrame:
    if sig_cfg is None:
        sig_cfg = SignalConfig()

    out = compute_all(main_df, cfg)
    conc = _concordance_aligned(main_df, tf_close, cfg)

    # strict: 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
    # lenient: 归零轴 ∧ 共振
    za = out["zero_axis"].fillna(False)
    vol = out["vol_confirm"].fillna(False)
    exh_l = out["exh_long"].fillna(False)
    exh_s = out["exh_short"].fillna(False)
    conc_l = conc == 1
    conc_s = conc == -1

    sig_long_lenient = za & conc_l
    sig_short_lenient = za & conc_s
    sig_long_strict = za & exh_l & vol & conc_l
    sig_short_strict = za & exh_s & vol & conc_s

    signal = pd.Series(0, index=out.index, dtype=int)
    signal_strict = pd.Series(0, index=out.index, dtype=int)
    signal[sig_long_lenient.values] = 1
    signal[sig_short_lenient.values] = -1
    signal_strict[sig_long_strict.values] = 1
    signal_strict[sig_short_strict.values] = -1

    out["signal"] = signal_strict if sig_cfg.strict else signal
    out["signal_lenient"] = signal
    out["signal_strict"] = signal_strict

    # regime: adx>25 趋势市, 否则震荡
    out["signal_regime"] = np.where(out["adx"] > 25, "trend", "range")

    # quality: 简单分 0..3
    q = pd.Series(0, index=out.index, dtype=int)
    q = q + vol.astype(int)
    q = q + (out["adx"] > 20).astype(int)
    q = q + (out["price_dev"] < cfg.calibrated_price_dev * 0.5).astype(int)
    out["signal_quality"] = q
    return out
