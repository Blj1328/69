"""kmt.indicators - K线动能理论指标层。

实现宋健毅《K线动能理论》核心概念:
  - 归零轴 (zero axis): 价格贴近EMA52 + DIF归零 + MACD转向 + 多级别共振
  - 动能底线 (kinetic baseline): 用于移动止损
  - 0号K线竭尽 (exhaustion at bar-0): 量价配合确认
  - 动能背离 (kinetic divergence)

所有阈值均可由 calibrate_thresholds 在样本内自适应标定, 避免前视。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple, Sequence, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# KineticConfig
# ---------------------------------------------------------------------------
@dataclass
class KineticConfig:
    # EMA / 价格偏离
    ema_period: int = 52
    price_dev_threshold: float = 0.025          # 价格贴近EMA52偏差<2.5%
    # DIF归零动态阈值 max(0.15%×价, 0.5×ATR)
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    # MACD转向窗口: 最近3根HIST由负转正/由正转负
    macd_turn_window: int = 3
    # 多级别共振
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    # 0号K线竭尽窗口
    exh_window: int = 8
    # MACD 参数
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # ATR / ADX
    atr_period: int = 14
    adx_period: int = 14
    # 量能确认
    vol_ma_period: int = 20
    vol_ratio_threshold: float = 1.0


# ---------------------------------------------------------------------------
# 基础指标
# ---------------------------------------------------------------------------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    plus_dm = (high.diff()).where((high.diff() > -low.diff()) & (high.diff() > 0), 0.0)
    minus_dm = (-low.diff()).where((-low.diff() > high.diff()) & (-low.diff() > 0), 0.0)
    tr = pd.concat(
        [(high - low).abs(), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_ = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_.replace(0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


# ---------------------------------------------------------------------------
# 归零轴 4条件
# ---------------------------------------------------------------------------
def _dif_zero_threshold(close: pd.Series, atr_series: pd.Series, cfg: KineticConfig) -> pd.Series:
    """动态阈值 max(0.15%×价, 0.5×ATR)"""
    pct_thresh = cfg.dif_zero_min_pct * close.abs()
    atr_thresh = cfg.dif_zero_atr_mult * atr_series
    return np.maximum(pct_thresh, atr_thresh)


def _macd_turning(hist: pd.Series, window: int) -> pd.Series:
    """最近 window 根 HIST 由负转正 (long_turn) 或由正转负 (short_turn)。
    返回: +1 long_turn, -1 short_turn, 0 otherwise
    """
    sign = np.sign(hist)
    # 在 window 内是否发生符号翻转
    pos2neg = (sign.shift(1) > 0) & (sign < 0)
    neg2pos = (sign.shift(1) < 0) & (sign > 0)
    # 翻转必须发生在最近 window 根内
    def recent(s: pd.Series) -> pd.Series:
        return s.rolling(window, min_periods=1).max().astype(bool)
    long_turn = recent(neg2pos.fillna(False))
    short_turn = recent(pos2neg.fillna(False))
    out = pd.Series(0, index=hist.index, dtype=int)
    out[long_turn] = 1
    out[short_turn] = -1
    return out


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig, higher_tf_signals: Optional[pd.Series] = None) -> pd.DataFrame:
    """归零轴 4 条件:
       (1) 价格贴近EMA52 偏差 < price_dev_threshold
       (2) DIF归零 (|DIF| < 动态阈值 max(0.15%×价, 0.5×ATR))
       (3) MACD转向 (最近 macd_turn_window 根 HIST 由负转正 / 由正转负)
       (4) 多级别共振 (higher_tf_signals 同向)
    输出列:
       za_price_dev, za_dif_norm, za_dif_zero, za_macd_turn, za_concordance,
       za_long, za_short, za_long_strict, za_short_strict
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    atr_series = atr(df, cfg.atr_period)
    dif, dea, hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)

    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif_zero_thresh = _dif_zero_threshold(close, atr_series, cfg)
    dif_norm = dif.abs() / dif_zero_thresh.replace(0, np.nan)
    dif_zero = dif_norm < 1.0  # |DIF| < 动态阈值

    macd_turn = _macd_turning(hist, cfg.macd_turn_window)

    # 多级别共振: higher_tf_signals 索引为对应大级别K线 close_time, 取 +1/-1/0
    if cfg.tf_concordance_need and higher_tf_signals is not None:
        # signals.py 中通过 _concordance_aligned 做防前视对齐
        concordance = higher_tf_signals.reindex(df.index).fillna(0).astype(int)
    else:
        concordance = pd.Series(0, index=df.index, dtype=int)

    out = pd.DataFrame(index=df.index)
    out["ema52"] = ema52
    out["atr"] = atr_series
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["za_price_dev"] = price_dev
    out["za_dif_norm"] = dif_norm
    out["za_dif_zero"] = dif_zero.astype(int)
    out["za_macd_turn"] = macd_turn
    out["za_concordance"] = concordance

    # 条件1: 价格贴近
    cond_price = price_dev < cfg.price_dev_threshold
    # 条件2: DIF归零
    cond_dif = dif_zero
    # 条件3: MACD转向
    cond_turn_long = macd_turn == 1
    cond_turn_short = macd_turn == -1
    # 条件4: 共振
    concord_long = concordance >= 1
    concord_short = concordance <= -1

    out["za_long"] = (cond_price & cond_dif & cond_turn_long).astype(int)
    out["za_short"] = (cond_price & cond_dif & cond_turn_short).astype(int)
    out["za_long_strict"] = (cond_price & cond_dif & cond_turn_long & concord_long).astype(int)
    out["za_short_strict"] = (cond_price & cond_dif & cond_turn_short & concord_short).astype(int)
    return out


# ---------------------------------------------------------------------------
# 0号K线竭尽 (Exhaustion)
# ---------------------------------------------------------------------------
def exhaustion(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """0号K线竭尽: 在最近 exh_window 根内的极值点 + 量能放大确认。

    exh_long: 最近 window 根出现新低 + 当前bar收阳 + 量能放大
    exh_short: 最近 window 根出现新高 + 当前bar收阴 + 量能放大
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    vol = df["volume"]
    vol_ma = vol.rolling(cfg.vol_ma_period, min_periods=1).mean()
    vol_confirm = (vol > vol_ma * cfg.vol_ratio_threshold).astype(int)

    roll_low = low.rolling(cfg.exh_window, min_periods=1).min()
    roll_high = high.rolling(cfg.exh_window, min_periods=1).max()
    is_new_low = (low <= roll_low).astype(int)
    is_new_high = (high >= roll_high).astype(int)
    bull_bar = (close > open_).astype(int)
    bear_bar = (close < open_).astype(int)

    exh_long = (is_new_low & bull_bar & vol_confirm).astype(int)
    exh_short = (is_new_high & bear_bar & vol_confirm).astype(int)

    out = pd.DataFrame(index=df.index)
    out["vol_confirm"] = vol_confirm
    out["exh_long"] = exh_long
    out["exh_short"] = exh_short
    return out


# ---------------------------------------------------------------------------
# 动能底线 (Kinetic Baseline) - 用于 kinetic_trail 移动止损
# ---------------------------------------------------------------------------
def kinetic_baseline(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """动能底线 (基线版, 用 EMA(EMA52, 5) 作惰性底线, 保留作为对照)。

    保留 kinetic_baseline 列以兼容旧 kinetic_trail 模式。
    新 spec 版本见 kinetic_baseline_spec()。
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    baseline = ema(ema52, 5)
    out = pd.DataFrame(index=df.index)
    out["kinetic_baseline"] = baseline
    return out


def kinetic_baseline_spec(df: pd.DataFrame, cfg: KineticConfig,
                          trend_window: int = 4) -> pd.DataFrame:
    """宋健毅 spec 版动能底线 (0号K线 → 倒推3根 → 3号K线极值)。

    定义:
      多头: 在上升趋势中, 当某根K线高点不创新高(=0号K线), 倒推3根,
            取3号K线的最低价 = 上涨动能底线。
            持仓期间动能底线 = max(初始入场底线, 最近0号K线对应的3号最低)
      空头: 在下跌趋势中, 当某根K线低点不创新低(=0号K线), 倒推3根,
            取3号K线的最高价 = 下跌动能底线。
            持仓期间动能底线 = min(初始入场底线, 最近0号K线对应的3号最高)

    trend_window: 用于判定"高点不创新高"的对比窗口 (默认4根, 即0号K线高点 <
                   前 trend_window-1 根的最大高点)
    """
    high = df["high"].values
    low = df["low"].values
    n = len(df)

    # 多头: 0号K线 = 当前高点 < 前 trend_window-1 根的最高高点
    prev_high_max = pd.Series(high).rolling(trend_window, min_periods=1).max().shift(1).values
    zero_long_mask = (high < prev_high_max)  # 高点不创新高
    # 空头: 0号K线 = 当前低点 > 前 trend_window-1 根的最低低点
    prev_low_min = pd.Series(low).rolling(trend_window, min_periods=1).min().shift(1).values
    zero_short_mask = (low > prev_low_min)  # 低点不创新低

    # 倒推3根: 0号K线位置 i, 3号K线位置 i-3
    kb_long = np.full(n, np.nan)   # 上涨动能底线 = 3号K线最低价
    kb_short = np.full(n, np.nan)  # 下跌动能底线 = 3号K线最高价
    for i in range(n):
        if zero_long_mask[i] and i - 3 >= 0:
            kb_long[i] = low[i - 3]
        if zero_short_mask[i] and i - 3 >= 0:
            kb_short[i] = high[i - 3]

    # 持仓期间的移动底线: 多头取最近一次有效 kb_long 向前填充 (高点抬高才更新)
    # 用向前填充方式: 当前bar可见最近一次0号K线产生的底线
    kb_long_series = pd.Series(kb_long, index=df.index)
    kb_short_series = pd.Series(kb_short, index=df.index)
    # 向前填充: 持仓期间最近一次0号K线的底线
    kb_long_ffill = kb_long_series.ffill()
    kb_short_ffill = kb_short_series.ffill()

    out = pd.DataFrame(index=df.index)
    out["kinetic_baseline"] = kinetic_baseline(df, cfg)["kinetic_baseline"]  # 兼容
    out["kinetic_baseline_spec_long"] = kb_long_ffill
    out["kinetic_baseline_spec_short"] = kb_short_ffill
    out["zero_long_bar"] = pd.Series(zero_long_mask.astype(int), index=df.index)
    out["zero_short_bar"] = pd.Series(zero_short_mask.astype(int), index=df.index)
    return out


# ---------------------------------------------------------------------------
# 阈值标定 (样本内)
# ---------------------------------------------------------------------------
def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                         price_dev_quantile: float = 0.25,
                         dif_norm_quantile: float = 0.20) -> KineticConfig:
    """样本内自适应标定:
       price_dev_threshold ← price_dev 25th 分位
       dif_zero_min_pct    ← dif_norm 20th 分位 / mean_price 比例
    返回新的 cfg (不修改原对象)。
    """
    close = df["close"]
    ema52 = ema(close, cfg.ema_period)
    atr_series = atr(df, cfg.atr_period)
    dif, _, _ = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    dif_zero_thresh = _dif_zero_threshold(close, atr_series, cfg)
    dif_norm = dif.abs() / dif_zero_thresh.replace(0, np.nan)

    pd_q = float(np.nanquantile(price_dev.values, price_dev_quantile))
    dn_q = float(np.nanquantile(dif_norm.values, dif_norm_quantile))
    # 限定在合理区间, 防止极端值
    pd_q = max(0.005, min(0.05, pd_q))
    # 用 dif_norm 分位反推 dif_zero_min_pct: dn_q = dif / max(pct*price, atr_mult*atr)
    # 简化为: 用当前 dif_zero_min_pct 调整比例
    if dn_q > 0 and not np.isnan(dn_q):
        new_pct = cfg.dif_zero_min_pct * (1.0 / max(dn_q, 0.1))
        new_pct = max(0.0005, min(0.005, new_pct))
    else:
        new_pct = cfg.dif_zero_min_pct

    new_cfg = KineticConfig(**{**asdict(cfg),
                               "price_dev_threshold": pd_q,
                               "dif_zero_min_pct": new_pct})
    return new_cfg


# ---------------------------------------------------------------------------
# compute_all
# ---------------------------------------------------------------------------
def compute_all(df: pd.DataFrame, cfg: KineticConfig,
                higher_tf_signals: Optional[pd.Series] = None) -> pd.DataFrame:
    """一次性计算全部指标列。返回原 df 副本 + 新增列:
       ema52, atr, dif, dea, hist, adx,
       za_price_dev, za_dif_norm, za_dif_zero, za_macd_turn, za_concordance,
       za_long, za_short, za_long_strict, za_short_strict,
       vol_confirm, exh_long, exh_short,
       kinetic_baseline, kinetic_baseline_spec_long, kinetic_baseline_spec_short,
       zero_long_bar, zero_short_bar
    """
    out = df.copy()
    za = zero_axis_pattern(df, cfg, higher_tf_signals)
    ex = exhaustion(df, cfg)
    kb = kinetic_baseline_spec(df, cfg)
    adx_series = adx(df, cfg.adx_period)
    out["ema52"] = za["ema52"]
    out["atr"] = za["atr"]
    out["dif"] = za["dif"]
    out["dea"] = za["dea"]
    out["hist"] = za["hist"]
    out["adx"] = adx_series
    out["za_price_dev"] = za["za_price_dev"]
    out["za_dif_norm"] = za["za_dif_norm"]
    out["za_dif_zero"] = za["za_dif_zero"]
    out["za_macd_turn"] = za["za_macd_turn"]
    out["za_concordance"] = za["za_concordance"]
    out["za_long"] = za["za_long"]
    out["za_short"] = za["za_short"]
    out["za_long_strict"] = za["za_long_strict"]
    out["za_short_strict"] = za["za_short_strict"]
    out["vol_confirm"] = ex["vol_confirm"]
    out["exh_long"] = ex["exh_long"]
    out["exh_short"] = ex["exh_short"]
    out["kinetic_baseline"] = kb["kinetic_baseline"]
    out["kinetic_baseline_spec_long"] = kb["kinetic_baseline_spec_long"]
    out["kinetic_baseline_spec_short"] = kb["kinetic_baseline_spec_short"]
    out["zero_long_bar"] = kb["zero_long_bar"]
    out["zero_short_bar"] = kb["zero_short_bar"]
    return out
