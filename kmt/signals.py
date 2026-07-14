"""信号引擎: 多周期共振打分, 融合归零轴主策略与辅助策略。

打分维度 (对应 weights 配置):
  - zero_axis       归零轴形态 (主, 0.45)
  - kinetic_line    动能底线/警戒线突破 (0.25)
  - divergence      动能背离 (0.15)
  - volume          量能配合 (0.10)
  - tf_concordance  多周期共振 (0.05)

输出每根K线的 long_score / short_score 与最终信号 (1=多, -1=空, 0=空仓)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all, detect_kinetic_lines, zero_axis_pattern


@dataclass
class SignalConfig:
    weights: dict = None
    entry_score_long: float = 0.60
    entry_score_short: float = 0.60
    min_tf_concordance: int = 3
    tf_intervals: tuple = ("15m", "1h", "4h", "1d")
    require_cross_up: bool = True
    # 趋势强度过滤 (落实理论"仅适用单边趋势, 震荡市慎用")
    use_trend_filter: bool = True
    adx_threshold: float = 20.0   # ADX >= 该值才允许开仓

    def __post_init__(self):
        if self.weights is None:
            self.weights = dict(
                zero_axis=0.45, kinetic_line=0.25, divergence=0.15,
                volume=0.10, tf_concordance=0.05,
            )


def _main_tf_scores(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """主周期上各维度的原始打分 (long/short 分量)。"""
    df = compute_all(df, cfg)
    w = dict(zero_axis=0.45, kinetic_line=0.25, divergence=0.15,
             volume=0.10, tf_concordance=0.05)

    # ---- 归零轴形态 (主) ----
    # 仅当形态真正触发才计满分, 不再给"站上零轴"常驻分 (避免信号过松)
    za_long = df["za_long_signal"].astype(float)
    za_short = df["za_short_signal"].astype(float)
    # 零轴上穿 / 零轴上方金叉 也算有效归零轴形态
    za_long = za_long.where(~(df["za_cross_up"].fillna(False)), 1.0)
    za_short = za_short.where(~(df["za_cross_dn"].fillna(False)), 1.0)

    # ---- 动能底线/警戒线突破 ----
    kl_long = pd.Series(0.0, index=df.index)
    kl_short = pd.Series(0.0, index=df.index)
    # 警戒线被收盘价突破(放量) => 做多进场
    break_warning = (df["close"] > df["kinetic_warning_line"]) & \
                    df["kinetic_warning_line"].notna() & df["vol_surge"].fillna(False)
    kl_long = kl_long.where(~break_warning, 1.0)
    # 动能底线被收盘价跌破(放量) => 做空/离场
    break_bottom = (df["close"] < df["kinetic_bottom_line"]) & \
                   df["kinetic_bottom_line"].notna() & df["vol_surge"].fillna(False)
    kl_short = kl_short.where(~break_bottom, 1.0)
    # 动能底线仍生效 => 多头保护
    kl_long = kl_long + df["bottom_active"].astype(float) * 0.3

    # ---- 动能背离 ----
    div_long = df["bottom_divergence"].astype(float)
    div_short = df["top_divergence"].astype(float)

    # ---- 量能配合 ----
    vol_long = (df["close"] > df["open"]) & df["vol_surge"].fillna(False)
    vol_short = (df["close"] < df["open"]) & df["vol_surge"].fillna(False)
    vol_long = vol_long.astype(float) * 0.7
    vol_short = vol_short.astype(float) * 0.7

    out = pd.DataFrame(index=df.index)
    out["za_long"] = za_long.clip(0, 1)
    out["za_short"] = za_short.clip(0, 1)
    out["kl_long"] = kl_long.clip(0, 1)
    out["kl_short"] = kl_short.clip(0, 1)
    out["div_long"] = div_long
    out["div_short"] = div_short
    out["vol_long"] = vol_long
    out["vol_short"] = vol_short
    # 把主周期指标列一并返回供策略使用
    for col in ["close", "high", "low", "open", "volume",
                "kinetic_bottom_line", "kinetic_warning_line",
                "bottom_active", "warning_active",
                "dif", "dea", "hist", "atr", "adx", "vol_surge",
                "za_long_signal", "za_short_signal",
                "za_cross_up", "za_cross_dn",
                "golden_cross", "death_cross",
                "top_divergence", "bottom_divergence"]:
        if col in df.columns:
            out[col] = df[col]
    return out


def _tf_concordance(multi_tf: dict, cfg: KineticConfig,
                    intervals: tuple) -> tuple[pd.Series, pd.Series]:
    """多周期归零轴方向共振: 统计各周期 DIF 站上/下零轴的数量。"""
    # 以最长周期(1d)的索引为基准做 reindex 到主周期
    long_cnt = None
    short_cnt = None
    for iv in intervals:
        if iv not in multi_tf or multi_tf[iv].empty:
            continue
        df_iv = compute_all(multi_tf[iv].copy(), cfg)
        up = (df_iv["dif"] > 0).astype(float)
        dn = (df_iv["dif"] < 0).astype(float)
        up = up.reindex(multi_tf[intervals[1]].index, method="ffill") \
            if intervals[1] in multi_tf else up
        if long_cnt is None:
            long_cnt = up
            short_cnt = dn
        else:
            long_cnt = long_cnt.add(up, fill_value=0)
            short_cnt = short_cnt.add(dn, fill_value=0)
    if long_cnt is None:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    return long_cnt, short_cnt


class SignalEngine:
    """融合多周期与多策略的信号打分引擎。"""

    def __init__(self, kcfg: KineticConfig, scfg: SignalConfig):
        self.kcfg = kcfg
        self.scfg = scfg

    def generate(self, main_df: pd.DataFrame,
                 multi_tf: Optional[dict] = None) -> pd.DataFrame:
        w = self.scfg.weights
        scores = _main_tf_scores(main_df, self.kcfg)

        long_score = (
            scores["za_long"] * w["zero_axis"] +
            scores["kl_long"] * w["kinetic_line"] +
            scores["div_long"] * w["divergence"] +
            scores["vol_long"] * w["volume"]
        )
        short_score = (
            scores["za_short"] * w["zero_axis"] +
            scores["kl_short"] * w["kinetic_line"] +
            scores["div_short"] * w["divergence"] +
            scores["vol_short"] * w["volume"]
        )

        # 多周期共振加成
        if multi_tf:
            long_cnt, short_cnt = _tf_concordance(
                multi_tf, self.kcfg, self.scfg.tf_intervals)
            if not long_cnt.empty:
                lc = long_cnt.reindex(scores.index, method="ffill").fillna(0)
                sc = short_cnt.reindex(scores.index, method="ffill").fillna(0)
                n = len([i for i in self.scfg.tf_intervals if i in multi_tf]) or 1
                long_score = long_score + (lc / n) * w["tf_concordance"]
                short_score = short_score + (sc / n) * w["tf_concordance"]
                scores["tf_long_cnt"] = lc
                scores["tf_short_cnt"] = sc

        scores["long_score"] = long_score.clip(0, 1)
        scores["short_score"] = short_score.clip(0, 1)

        # 趋势强度过滤: ADX 不足视为震荡市, 不开新仓 (理论要求"仅适用单边趋势")
        trend_ok = pd.Series(True, index=scores.index)
        if self.scfg.use_trend_filter and "adx" in scores.columns:
            trend_ok = scores["adx"] >= self.scfg.adx_threshold
            scores["trend_ok"] = trend_ok

        # 多周期共振门槛: 同向周期数需达到 min_tf_concordance
        concord_ok = pd.Series(True, index=scores.index)
        if multi_tf and "tf_long_cnt" in scores.columns:
            n_tf = len([i for i in self.scfg.tf_intervals if i in multi_tf])
            need = min(self.scfg.min_tf_concordance, n_tf)
            concord_long = scores["tf_long_cnt"] >= need
            concord_short = scores["tf_short_cnt"] >= need
        else:
            concord_long = concord_short = concord_ok

        # ===== 形态门控 (归零轴形态为主) =====
        # 必须出现归零轴形态(za_long_signal / za_short_signal / 零轴穿越)才考虑入场,
        # 其余维度仅作过滤与排序, 避免常驻分导致信号过松。
        za_long_fire = scores["za_long_signal"].fillna(False) if "za_long_signal" in scores else False
        za_short_fire = scores["za_short_signal"].fillna(False) if "za_short_signal" in scores else False
        za_cross_up = scores["za_cross_up"].fillna(False) if "za_cross_up" in scores else False
        za_cross_dn = scores["za_cross_dn"].fillna(False) if "za_cross_dn" in scores else False
        pattern_long = za_long_fire | za_cross_up
        pattern_short = za_short_fire | za_cross_dn

        sig = pd.Series(0, index=scores.index, dtype=int)
        long_valid = pattern_long & trend_ok & concord_long & \
                     (scores["long_score"] >= scores["short_score"])
        short_valid = pattern_short & trend_ok & concord_short & \
                      (scores["short_score"] >= scores["long_score"])
        # 同根冲突时取分数高者
        both = long_valid & short_valid
        long_valid = long_valid & ~both
        sig[long_valid] = 1
        sig[short_valid] = -1
        scores["signal"] = sig
        return scores
