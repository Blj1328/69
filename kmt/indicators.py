"""kmt.indicators — 宋健毅K线动能理论核心指标 (spec-compliant).

实现要点:
- KineticConfig 含 spec 参数: ema_period=52, price_dev_threshold=0.025,
  dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5, macd_turn_window=3,
  tf_concordance_need, tf_concordance_intervals=("1d",), exh_window=8
- zero_axis_pattern 实现 4 条件:
  1) 价格贴近EMA52偏差 < price_dev_threshold (默认2.5%)
  2) DIF归零动态阈值 max(dif_zero_min_pct*price, dif_zero_atr_mult*ATR)
  3) MACD转向 macd_turn_window内 HIST 由负转正/由正转负
  4) 多级别共振 (tf_concordance_intervals 大级别K线收盘价趋势)
- calibrate_thresholds: 样本内 price_dev 25th 分位 / dif_norm 20th 分位
- compute_all 输出: price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class KineticConfig:
    # MACD / EMA
    ema_fast: int = 12
    ema_slow: int = 26
    ema_signal: int = 9
    ema_period: int = 52              # spec: 归零轴 EMA52
    # 归零轴动态阈值
    price_dev_threshold: float = 0.025   # spec: 价格贴近EMA52 偏差<2.5%
    dif_zero_min_pct: float = 0.0015     # spec: DIF归零最小阈值 0.15%×价
    dif_zero_atr_mult: float = 0.5       # spec: DIF归零 ATR 乘数
    macd_turn_window: int = 3            # spec: MACD转向窗口
    # 多级别共振
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    # 0号K线竭尽
    exh_window: int = 8                  # spec: 竭尽判定窗口
    # ATR
    atr_period: int = 14
    # ADX
    adx_period: int = 14
    # 量能确认
    vol_ma_period: int = 20
    vol_ratio_threshold: float = 1.2


# ---------------------------------------------------------------------------
# 基础指标
# ---------------------------------------------------------------------------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def macd(close: pd.Series, cfg: KineticConfig) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """返回 (DIF, DEA, HIST)."""
    fast = ema(close, cfg.ema_fast)
    slow = ema(close, cfg.ema_slow)
    dif = fast - slow
    dea = ema(dif, cfg.ema_signal)
    hist = (dif - dea) * 2.0  # 国内常用 (*2)
    return dif, dea, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    tr = pd.concat([
        (high - low).abs(),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_ = tr.ewm(span=period, adjust=False, min_periods=period).mean()
    plus_di = 100 * (plus_dm.ewm(span=period, adjust=False, min_periods=period).mean() / atr_.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(span=period, adjust=False, min_periods=period).mean() / atr_.replace(0, np.nan))
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(span=period, adjust=False, min_periods=period).mean()


# ---------------------------------------------------------------------------
# 单级别计算 (供多级别共振复用)
# ---------------------------------------------------------------------------
def compute_single_tf(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """对单一时间级别计算动能指标, 返回带新列的 df (副本)."""
    out = df.copy()
    close = out["close"]
    out["ema52"] = ema(close, cfg.ema_period)
    dif, dea, hist = macd(close, cfg)
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["atr"] = atr(out, cfg.atr_period)
    out["adx"] = adx(out, cfg.adx_period)

    # 价格贴近EMA52的偏离度 (绝对值比率)
    out["price_dev"] = ((close - out["ema52"]).abs() / out["ema52"].replace(0, np.nan)).fillna(0.0)

    # DIF归零度 (绝对值 / price), 后续 calibrate_thresholds 会重设阈值
    out["dif_norm"] = (dif.abs() / close.replace(0, np.nan)).fillna(0.0)

    # 量能确认: 当前成交量 > MA(vol,20) × 1.2
    vol_ma = out["volume"].rolling(cfg.vol_ma_period, min_periods=1).mean()
    out["vol_confirm"] = (out["volume"] > vol_ma * cfg.vol_ratio_threshold).astype(int)

    # MACD转向: 最近 macd_turn_window 根 HIST 由负转正/由正转负
    # 用 hist 符号在过去 w 根内是否发生过翻转判定
    w = cfg.macd_turn_window
    pos = (hist > 0).astype(int)
    # 当前符号 != w 根前符号 -> 窗口内出现过翻转
    out["macd_turn"] = (pos.diff(w) != 0).astype(int)

    # MACD缩脚伸头 (新假设B, 搜索发现): |hist| 连续 w 根递减 = 动能衰竭
    # 领先 macd_turn(翻转) 1-3 天触发, 是"埋伏"而非"追涨"入场时机
    abs_hist = hist.abs()
    # 检查最近 w 根 |hist| 严格递减
    shrink = pd.Series(True, index=out.index)
    for k in range(1, w + 1):
        shrink = shrink & (abs_hist < abs_hist.shift(k))
    out["macd_shrink"] = shrink.astype(int)

    # 0号K线竭尽 (exh_long/exh_short): 收盘价相对 exh_window 内极值的反向突破
    win = cfg.exh_window
    roll_high = out["high"].rolling(win, min_periods=1).max().shift(1)
    roll_low = out["low"].rolling(win, min_periods=1).min().shift(1)
    # exh_long: 之前创新低后, 当前收盘回升 > 0.3*ATR (动能衰竭做多)
    # exh_short: 之前创新高后, 当前收盘回落 > 0.3*ATR (动能衰竭做空)
    out["exh_long"] = (
        (out["low"] <= roll_low + 1e-9) & (out["close"] > out["low"] + 0.3 * out["atr"])
    ).astype(int)
    out["exh_short"] = (
        (out["high"] >= roll_high - 1e-9) & (out["close"] < out["high"] - 0.3 * out["atr"])
    ).astype(int)

    return out


# ---------------------------------------------------------------------------
# 多级别共振对齐 (防前视: 只用主bar开盘前已收盘的大级别K线)
# ---------------------------------------------------------------------------
def _concordance_aligned(
    main_df: pd.DataFrame,
    tf_frames: dict,
    intervals: Sequence[str],
) -> pd.Series:
    """对每根主bar, 用其 close_time 在大级别 close_time 数组上 searchsorted,
    只采用 close_time <= 主bar close_time 的大级别K线 (已收盘), 防前视。

    返回布尔 Series: 主bar 与所有大级别方向同向为 True。
    方向判定: 大级别 close > ema52 视为多头, close < ema52 视为空头。
    """
    n = len(main_df)
    aligned = np.ones(n, dtype=bool)
    main_close_time = main_df["close_time"].values if "close_time" in main_df.columns else main_df.index.values

    for iv in intervals:
        if iv not in tf_frames:
            continue
        tf_df = tf_frames[iv]
        if "close_time" not in tf_df.columns:
            tf_df = tf_df.copy()
            tf_df["close_time"] = tf_df.index.values
        tf_ct = tf_df["close_time"].values
        tf_dir = np.where(tf_df["close"].values > tf_df["ema52"].values, 1, -1)

        # idx[i] = 主bar i 的 close_time 在 tf_ct 中的右插位置 - 1
        # 即: 最后一个 tf close_time <= 主bar close_time
        idx = np.searchsorted(tf_ct, main_close_time, side="right") - 1
        valid = idx >= 0
        # 对无效位置 (主bar早于所有tf K线), 视为不共振
        main_dir = np.where(main_df["close"].values > main_df["ema52"].values, 1, -1)
        agree = np.zeros(n, dtype=bool)
        agree[valid] = tf_dir[idx[valid]] == main_dir[valid]
        aligned &= agree

    return pd.Series(aligned, index=main_df.index)


# ---------------------------------------------------------------------------
# 归零轴 4 条件 (zero_axis_pattern)
# ---------------------------------------------------------------------------
def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig, concordance: pd.Series = None,
                      macd_cond_col: str = "macd_turn") -> pd.Series:
    """归零轴 4 条件:
    1) price_dev < price_dev_threshold (价格贴近EMA52)
    2) |DIF| < max(dif_zero_min_pct*price, dif_zero_atr_mult*ATR) (DIF归零动态阈值)
    3) macd_cond_col (默认 macd_turn 翻转; 假设B 用 macd_shrink 缩脚伸头)
    4) 多级别共振 (concordance)
    """
    price = df["close"]
    dif = df["dif"]
    atr_v = df["atr"]
    price_dev = df["price_dev"]

    cond1 = price_dev < cfg.price_dev_threshold
    dyn_thresh = np.maximum(
        cfg.dif_zero_min_pct * price,
        cfg.dif_zero_atr_mult * atr_v,
    )
    cond2 = dif.abs() < dyn_thresh
    if macd_cond_col in df.columns:
        cond3 = df[macd_cond_col].astype(bool)
    else:
        cond3 = df["macd_turn"].astype(bool)
    if concordance is None:
        cond4 = pd.Series(True, index=df.index)
    else:
        cond4 = concordance.reindex(df.index).fillna(False)
    return (cond1 & cond2 & cond3 & cond4).astype(int)


# ---------------------------------------------------------------------------
# 标定 (样本内)
# ---------------------------------------------------------------------------
def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                         price_dev_q: float = 0.25,
                         dif_norm_q: float = 0.20) -> KineticConfig:
    """用样本内分位数标定 price_dev_threshold 与 dif_zero_min_pct。

    - price_dev_threshold = 样本内 price_dev 的 25th 分位
    - dif_zero_min_pct    = 样本内 dif_norm 的 20th 分位 (作为百分比阈值)
    """
    if "price_dev" not in df.columns or "dif_norm" not in df.columns:
        return cfg
    pd_q = float(np.nanquantile(df["price_dev"].values, price_dev_q))
    dn_q = float(np.nanquantile(df["dif_norm"].values, dif_norm_q))
    if not np.isfinite(pd_q) or pd_q <= 0:
        pd_q = cfg.price_dev_threshold
    if not np.isfinite(dn_q) or dn_q <= 0:
        dn_q = cfg.dif_zero_min_pct
    return replace(cfg, price_dev_threshold=pd_q, dif_zero_min_pct=dn_q)


# ---------------------------------------------------------------------------
# compute_all
# ---------------------------------------------------------------------------
def compute_all(df: pd.DataFrame, cfg: KineticConfig,
                tf_frames: dict | None = None) -> pd.DataFrame:
    """主入口: 计算 spec 要求的全部列。

    输出列: price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short,
            以及 ema52/dif/dea/hist/macd_turn/zero_axis/concordance
    """
    out = compute_single_tf(df, cfg)
    if cfg.tf_concordance_need and tf_frames:
        # 预计算大级别 ema52 等列
        prepared = {}
        for k, v in tf_frames.items():
            if "ema52" not in v.columns:
                v = compute_single_tf(v, cfg)
            prepared[k] = v
        concordance = _concordance_aligned(out, prepared, cfg.tf_concordance_intervals)
    else:
        concordance = pd.Series(True, index=out.index)
    out["concordance"] = concordance.astype(int)
    out["zero_axis"] = zero_axis_pattern(out, cfg, concordance, macd_cond_col="macd_turn")
    # 假设B: 缩脚伸头版归零轴 (用 macd_shrink 替代 macd_turn)
    if "macd_shrink" in out.columns:
        out["zero_axis_shrink"] = zero_axis_pattern(out, cfg, concordance, macd_cond_col="macd_shrink")
    return out
