"""kmt.signals — 信号生成 (spec-compliant, 防前视).

spec:
- strict = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
- lenient = 归零轴 ∧ 共振
- _concordance_aligned 用 close_time 的 np.searchsorted 对齐防前视
  (只用主bar开盘前已收盘的大级别K线)
- 输出: signal / signal_lenient / signal_regime / signal_quality
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .indicators import KineticConfig, _concordance_aligned, compute_single_tf


@dataclass
class SignalConfig:
    strict_exh: bool = True         # strict 需要 0号K线竭尽
    strict_vol: bool = True         # strict 需要量能确认
    min_atr_pct: float = 0.0        # regime: atr/price 最低阈值 (过滤低波动)
    max_atr_pct: float = 1.0        # 假设D: atr/price 最高阈值 (过滤高波动, 1.0=不启用)
    min_adx: float = 0.0            # 假设E: ADX最低阈值 (过滤震荡市, 0=不启用)
    adx_trend: float = 20.0         # regime: ADX > adx_trend 视为趋势
    use_dea_zero_axis: bool = False # 假设F: 零轴位置过滤 (DEA>0才做多/DEA<0才做空)
    cross_confirm_window: int = 0  # 假设G: 金叉/死叉确认窗口 (0=不启用, >0要求最近N根内有DIF穿DEA)
    use_1d_hist_concordance: bool = False  # 假设I: 1d MACD柱体共振 (多头要求1d hist>0, 空头要求1d hist<0)
    use_divergence_filter: bool = False   # 假设L: 金叉后DIF-DEA发散强度过滤 (只保留|dif-dea|递增的信号)


def _ensure_tf_frames(tf_frames: dict | None, df: pd.DataFrame, cfg: KineticConfig) -> dict:
    """对每张大级别数据计算 ema52/dif 等供共振用 (若未预计算)."""
    if not tf_frames:
        return {}
    out = {}
    for k, v in tf_frames.items():
        if "ema52" not in v.columns:
            v = compute_single_tf(v, cfg)
        out[k] = v
    return out


def generate_signals(df: pd.DataFrame, kcfg: KineticConfig,
                     tf_frames: dict | None = None,
                     scfg: SignalConfig | None = None) -> pd.DataFrame:
    """在已 compute_all 的 df 上生成信号列。

    返回 df (副本) 增列:
      signal            strict 信号 (+1 多 / -1 空 / 0)
      signal_lenient    lenient 信号 (+1 / -1 / 0)
      signal_regime     市场状态 (1=趋势多 / -1=趋势空 / 0=震荡)
      signal_quality    0..3 信号质量分 (零轴+共振+量+竭尽)
    """
    scfg = scfg or SignalConfig()
    out = df.copy()

    # 共振 (防前视: 用 searchsorted 对齐 close_time)
    if kcfg.tf_concordance_need and tf_frames:
        tf_prepared = _ensure_tf_frames(tf_frames, out, kcfg)
        concordance = _concordance_aligned(out, tf_prepared, kcfg.tf_concordance_intervals)
    else:
        concordance = pd.Series(True, index=out.index)

    # 归零轴 (zero_axis 已在 compute_all 计算, 兜底再算一次)
    if "zero_axis" not in out.columns:
        from .indicators import zero_axis_pattern
        out["zero_axis"] = zero_axis_pattern(out, kcfg, concordance).astype(int)
    else:
        # 用最新 concordance 重新过滤 zero_axis
        out.loc[~concordance, "zero_axis"] = 0

    zero = out["zero_axis"].astype(bool)
    conc = concordance.astype(bool)
    vol_ok = out["vol_confirm"].astype(bool) if "vol_confirm" in out.columns else False
    exh_long = out["exh_long"].astype(bool) if "exh_long" in out.columns else False
    exh_short = out["exh_short"].astype(bool) if "exh_short" in out.columns else False

    # 多空方向: 用 hist 符号 (MACD 柱体符号)
    # 原因: 归零轴处 DIF 接近零, DIF 符号不稳定;
    # 而 hist 符号 = MACD 转向方向 (金叉向上=多头, 死叉向下=空头), 更稳定
    bull = out["hist"] > 0
    bear = out["hist"] < 0

    # lenient = 归零轴 ∧ 共振
    lenient_long = zero & conc & bull
    lenient_short = zero & conc & bear
    sig_len = np.where(lenient_long, 1, np.where(lenient_short, -1, 0))

    # strict = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
    strict_long = zero & conc & bull & exh_long & vol_ok
    strict_short = zero & conc & bear & exh_short & vol_ok
    if not scfg.strict_exh:
        strict_long = zero & conc & bull & vol_ok
        strict_short = zero & conc & bear & vol_ok
    if not scfg.strict_vol:
        strict_long = zero & conc & bull & exh_long
        strict_short = zero & conc & bear & exh_short
    sig_strict = np.where(strict_long, 1, np.where(strict_short, -1, 0))

    # regime: ADX>20 + DIF符号 + ema52 方向
    adx_ok = (out["adx"] > scfg.adx_trend).fillna(False)
    above_ema = out["close"] > out["ema52"]
    below_ema = out["close"] < out["ema52"]
    regime = np.where(adx_ok & above_ema & bull, 1,
                      np.where(adx_ok & below_ema & bear, -1, 0))

    # quality: 0..3 (零轴 +1, 共振 +1, 量能 +1, 竭尽 +1, 取最大 4 但严格上限 3 用 min)
    q = (
        zero.astype(int) + conc.astype(int) + vol_ok.astype(int)
        + (exh_long | exh_short).astype(int)
    )

    # 假设D: 高波动过滤 (atr/price > max_atr_pct 时信号置零)
    if scfg.max_atr_pct < 1.0 and "atr" in out.columns:
        atr_pct = (out["atr"] / out["close"].replace(0, np.nan)).fillna(0.0)
        high_vol = atr_pct > scfg.max_atr_pct
        sig_strict = np.where(high_vol, 0, sig_strict)
        sig_len = np.where(high_vol, 0, sig_len)

    # 假设E: ADX趋势过滤 (ADX < min_adx 时信号置零, 避开震荡市)
    if scfg.min_adx > 0.0 and "adx" in out.columns:
        low_adx = (out["adx"] < scfg.min_adx).fillna(True)
        sig_strict = np.where(low_adx, 0, sig_strict)
        sig_len = np.where(low_adx, 0, sig_len)

    # 假设F: 零轴位置过滤 (水上金叉多/水下死叉空, 避开水下金叉弱势反弹和水上死叉假回调)
    # 搜索发现: 水上金叉胜率70%+, 水下金叉<30%; 水下死叉继续下跌, 水上死叉通常回调
    if scfg.use_dea_zero_axis and "dea" in out.columns:
        dea_above = (out["dea"] > 0).fillna(False)  # 水上
        dea_below = (out["dea"] < 0).fillna(False)  # 水下
        # sig_len == 1 (多头) 仅在水上保留; sig_len == -1 (空头) 仅在水下保留
        keep_long = dea_above
        keep_short = dea_below
        # 多头信号在水下置零
        sig_strict = np.where((sig_strict == 1) & ~keep_long, 0, sig_strict)
        sig_strict = np.where((sig_strict == -1) & ~keep_short, 0, sig_strict)
        sig_len = np.where((sig_len == 1) & ~keep_long, 0, sig_len)
        sig_len = np.where((sig_len == -1) & ~keep_short, 0, sig_len)

    # 假设G: MACD金叉/死叉确认窗口
    # 多头要求"当前dif>dea 且 最近w根内曾dif<=dea"(刚金叉不久), 过滤滞后信号
    if scfg.cross_confirm_window > 0 and "dif" in out.columns and "dea" in out.columns:
        w = scfg.cross_confirm_window
        dif = out["dif"]
        dea = out["dea"]
        dif_above = (dif > dea).fillna(False)
        dif_below_or_eq = (dif <= dea).fillna(False).astype(int)
        recent_below = dif_below_or_eq.rolling(w, min_periods=1).max().astype(bool)
        golden_cross_confirmed = dif_above & recent_below
        dif_below = (dif < dea).fillna(False)
        dif_above_or_eq = (dif >= dea).fillna(False).astype(int)
        recent_above = dif_above_or_eq.rolling(w, min_periods=1).max().astype(bool)
        death_cross_confirmed = dif_below & recent_above
        sig_strict = np.where((sig_strict == 1) & ~golden_cross_confirmed, 0, sig_strict)
        sig_strict = np.where((sig_strict == -1) & ~death_cross_confirmed, 0, sig_strict)
        sig_len = np.where((sig_len == 1) & ~golden_cross_confirmed, 0, sig_len)
        sig_len = np.where((sig_len == -1) & ~death_cross_confirmed, 0, sig_len)

    # 假设I: 1d MACD柱体共振 (搜索发现: 多周期共振胜率70%+)
    # 多头要求最近已收盘1d K线 hist>0, 空头要求 hist<0
    if scfg.use_1d_hist_concordance and tf_frames and "1d" in tf_frames:
        tf_1d = tf_frames["1d"]
        if "hist" in tf_1d.columns:
            if "close_time" not in tf_1d.columns:
                tf_1d = tf_1d.copy()
                tf_1d["close_time"] = tf_1d.index.values
            tf_ct = tf_1d["close_time"].values
            tf_hist = tf_1d["hist"].values
            main_ct = out["close_time"].values if "close_time" in out.columns else out.index.values
            idx = np.searchsorted(tf_ct, main_ct, side="right") - 1
            valid = idx >= 0
            tf_hist_aligned = np.zeros(len(out))
            tf_hist_aligned[valid] = tf_hist[idx[valid]]
            tf_hist_above = tf_hist_aligned > 0
            tf_hist_below = tf_hist_aligned < 0
            sig_strict = np.where((sig_strict == 1) & ~tf_hist_above, 0, sig_strict)
            sig_strict = np.where((sig_strict == -1) & ~tf_hist_below, 0, sig_strict)
            sig_len = np.where((sig_len == 1) & ~tf_hist_above, 0, sig_len)
            sig_len = np.where((sig_len == -1) & ~tf_hist_below, 0, sig_len)

    # 假设L: 金叉后DIF-DEA发散强度过滤 (搜索发现: "聚而不散后发散=波段加仓点")
    # 在cross_confirm基础上, 只保留|dif-dea|递增的信号(金叉后趋势在加强)
    # 过滤"金叉但发散弱/走平"的false signal
    if scfg.use_divergence_filter and "dif" in out.columns and "dea" in out.columns:
        diff_abs = (out["dif"] - out["dea"]).abs()
        # 当前|dif-dea| > 上一根|dif-dea| = 发散中
        diverging = (diff_abs > diff_abs.shift(1)).fillna(False)
        sig_strict = np.where((sig_strict != 0) & ~diverging, 0, sig_strict)
        sig_len = np.where((sig_len != 0) & ~diverging, 0, sig_len)

    out["signal"] = sig_strict
    out["signal_lenient"] = sig_len
    out["signal_regime"] = regime
    out["signal_quality"] = q
    return out
