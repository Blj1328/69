"""
kmt/signals.py
宋健毅 K线动能理论 - 信号层
spec-compliant:
- strict  = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
- lenient = 归零轴 ∧ 共振
- _concordance_aligned: close_time 的 np.searchsorted 对齐防前视
- 输出 signal/signal_lenient/signal_regime/signal_quality
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import KineticConfig


def _concordance_aligned(
    main_df: pd.DataFrame,
    higher_dfs: dict[str, pd.DataFrame],
) -> pd.Series:
    """
    防前视多级别共振: 对每个主bar的close_time, 用 np.searchsorted 找到
    大级别中 close_time <= 主bar.close_time 的最后一根K线,
    只使用已收盘的大级别数据.
    """
    idx = main_df.index
    out = pd.Series(True, index=idx)
    if not higher_dfs:
        return out

    main_close_time = main_df["close_time"].values

    for itv, hdf in higher_dfs.items():
        if hdf is None or len(hdf) == 0:
            continue
        h_close_time = hdf["close_time"].values
        # searchsorted side='right'-1 -> 最后一个 <= x 的索引
        pos = np.searchsorted(h_close_time, main_close_time, side="right") - 1
        valid = pos >= 0
        # 大级别方向: close vs ema52
        if "ema52" not in hdf:
            continue
        h_close = hdf["close"].values
        h_ema = hdf["ema52"].values
        aligned_close = np.where(valid, h_close[np.clip(pos, 0, len(h_close) - 1)], np.nan)
        aligned_ema = np.where(valid, h_ema[np.clip(pos, 0, len(h_ema) - 1)], np.nan)
        h_dir = np.where(aligned_close > aligned_ema, 1,
                         np.where(aligned_close < aligned_ema, -1, 0))

        m_close = main_df["close"].values
        m_ema = main_df["ema52"].values
        m_dir = np.where(m_close > m_ema, 1,
                         np.where(m_close < m_ema, -1, 0))

        agree = (h_dir == m_dir) & (h_dir != 0) & (m_dir != 0) & valid
        out = out & pd.Series(agree, index=idx)

    return out


def generate_signals(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """
    在已计算好指标的 df 上生成信号. df 需含 zero_axis, exh_long, exh_short,
    vol_confirm, concordance, hist, dif 等列.

    输出:
        signal:           strict 信号 (+1 多 / -1 空 / 0)
        signal_lenient:   lenient 信号
        signal_regime:    趋势状态 (+1 多头趋势 / -1 空头趋势 / 0)
        signal_quality:   0..3 质量分(strict条件满足数)
    """
    out = df.copy()

    # 共振(若indicators已计算concordance列, 直接用)
    if "concordance" in out and isinstance(out["concordance"], pd.Series):
        conc = out["concordance"].astype(bool)
    else:
        conc = pd.Series(True, index=out.index)

    # 归零轴
    za = out["zero_axis"].astype(bool) if "zero_axis" in out else pd.Series(False, index=out.index)

    # 0号K线竭尽
    exh_long = out["exh_long"].astype(bool) if "exh_long" in out else pd.Series(False, index=out.index)
    exh_short = out["exh_short"].astype(bool) if "exh_short" in out else pd.Series(False, index=out.index)

    # 量价确认
    vol_ok = out["vol_confirm"].astype(bool) if "vol_confirm" in out else pd.Series(False, index=out.index)

    # 信号方向: hist 由负转正 -> 多; 由正转负 -> 空
    sign_hist = np.sign(out["hist"])
    sign_prev = sign_hist.shift(1)
    turn_up = (sign_hist > 0) & (sign_prev <= 0)
    turn_dn = (sign_hist < 0) & (sign_prev >= 0)

    # 趋势状态
    out["signal_regime"] = np.where(out["close"] > out["ema52"], 1,
                                    np.where(out["close"] < out["ema52"], -1, 0))

    # strict: 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
    long_strict = za & exh_long & vol_ok & conc & turn_up
    short_strict = za & exh_short & vol_ok & conc & turn_dn
    out["signal"] = np.where(long_strict, 1, np.where(short_strict, -1, 0))

    # lenient: 归零轴 ∧ 共振 (方向同样由hist转向决定)
    long_lenient = za & conc & turn_up
    short_lenient = za & conc & turn_dn
    out["signal_lenient"] = np.where(long_lenient, 1, np.where(short_lenient, -1, 0))

    # 质量分(0..4): 归零轴(1) + 0号K线竭尽(1) + 量价(1) + 共振(1)
    quality = (
        za.astype(int) + exh_long.astype(int) + exh_short.astype(int) + vol_ok.astype(int) + conc.astype(int)
    )
    out["signal_quality"] = quality

    return out
