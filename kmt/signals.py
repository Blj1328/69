"""kmt.signals - 信号生成层。

条件链:
  strict   = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
  lenient  = 归零轴 ∧ 共振

防前视:
  - 信号 bar i 收盘才挂单, bar i+1 开盘成交 (backtest 处理)
  - 大级别共振: 用主 bar 的 close_time 在 higher_tf.close_time 上 np.searchsorted,
    只取 close_time <= 主bar close_time 的大级别 K 线信号 (即"主bar开盘前已收盘"的大级别K线)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all, zero_axis_pattern, exhaustion


@dataclass
class SignalConfig:
    use_strict: bool = False         # 默认 lenient
    require_vol_confirm: bool = True  # strict 需要


def _concordance_aligned(main_df: pd.DataFrame, higher_tf_df: pd.DataFrame,
                         higher_tf_signal: pd.Series) -> pd.Series:
    """将大级别信号防前视对齐到主级别。

    main_df: 主级别 df, 含 close_time (datetime/数字)
    higher_tf_df: 大级别 df, 含 close_time
    higher_tf_signal: 大级别信号 Series, index 为 higher_tf_df.index, 值 +1/-1/0

    返回: 主级别 df.index 上的 Series, +1/-1/0
    防前视: 主bar i 只能看到 close_time <= main_df.close_time[i] 的大级别K线信号
    """
    ht_close_time = higher_tf_df["close_time"].values
    ht_sig = higher_tf_signal.reindex(higher_tf_df.index).fillna(0).astype(int).values

    main_close_time = main_df["close_time"].values
    # searchsorted(side='right') 返回第一个 > main_close_time 的位置
    # 该位置之前 (含) 的所有大级别K线 close_time <= main_close_time, 已收盘
    idx = np.searchsorted(ht_close_time, main_close_time, side="right") - 1
    idx = np.clip(idx, -1, len(ht_close_time) - 1)
    aligned = np.where(idx < 0, 0, ht_sig[np.where(idx < 0, 0, idx)])
    return pd.Series(aligned, index=main_df.index, dtype=int)


def compute_higher_tf_signal(higher_tf_df: pd.DataFrame, cfg: KineticConfig) -> pd.Series:
    """大级别共振信号: 用大级别 MACD DIF 方向 (DIF>0 多头共振 / DIF<0 空头共振)。
    不用完整4条件归零轴, 否则大级别+小级别合取触发率极低。
    返回 +1/-1/0 Series, index = higher_tf_df.index。
    """
    from .indicators import macd as _macd
    close = higher_tf_df["close"]
    dif, _, _ = _macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    sig = pd.Series(0, index=higher_tf_df.index, dtype=int)
    sig[dif > 0] = 1
    sig[dif < 0] = -1
    return sig


def generate_signals(df: pd.DataFrame, cfg: KineticConfig,
                     higher_tf_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """生成信号. 输出列:
       signal (strict or lenient by cfg.use_strict)
       signal_lenient, signal_strict, signal_regime, signal_quality
       signal_regime: +1 多头机会 / -1 空头机会 / 0
       signal_quality: 0-3, 越大越强 (3=strict, 2=lenient, 1=共振动能, 0=无)
    """
    # 大级别共振信号 (防前视对齐)
    if cfg.tf_concordance_need and higher_tf_df is not None:
        ht_sig = compute_higher_tf_signal(higher_tf_df, cfg)
        concordance = _concordance_aligned(df, higher_tf_df, ht_sig)
    else:
        concordance = pd.Series(0, index=df.index, dtype=int)

    enriched = compute_all(df, cfg, higher_tf_signals=concordance)

    za_long = enriched["za_long"] == 1
    za_short = enriched["za_short"] == 1
    za_long_strict = enriched["za_long_strict"] == 1
    za_short_strict = enriched["za_short_strict"] == 1
    exh_long = enriched["exh_long"] == 1
    exh_short = enriched["exh_short"] == 1
    vol = enriched["vol_confirm"] == 1
    concord_long = concordance >= 1
    concord_short = concordance <= -1

    # strict = 归零轴(strict, 含共振) ∧ 0号K线竭尽 ∧ 量价
    strict_long = za_long_strict & exh_long & vol
    strict_short = za_short_strict & exh_short & vol
    # lenient = 归零轴(不含共振的4条件之3) ∧ 共振
    lenient_long = za_long & concord_long
    lenient_short = za_short & concord_short

    sig_strict = pd.Series(0, index=df.index, dtype=int)
    sig_strict[strict_long] = 1
    sig_strict[strict_short] = -1

    sig_lenient = pd.Series(0, index=df.index, dtype=int)
    sig_lenient[lenient_long] = 1
    sig_lenient[lenient_short] = -1

    sig = sig_strict if cfg.tf_concordance_need and False else sig_lenient  # 默认 lenient

    # regime: 多/空机会 (lenient 取向)
    regime = sig_lenient.copy()

    # quality: 0/1/2/3
    quality = pd.Series(0, index=df.index, dtype=int)
    quality[za_long | za_short] = 1
    quality[lenient_long | lenient_short] = 2
    quality[strict_long | strict_short] = 3

    out = enriched.copy()
    out["signal"] = sig
    out["signal_lenient"] = sig_lenient
    out["signal_strict"] = sig_strict
    out["signal_regime"] = regime
    out["signal_quality"] = quality
    return out
