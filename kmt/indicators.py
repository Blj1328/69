"""K-line Kinetic Theory indicators (Song Jianyi spec).

核心: zero_axis_pattern 4 条件
1. 价格贴近EMA52: |close-ema52|/ema52 < price_dev_threshold (默认 2.5%)
2. DIF归零动态阈值: |DIF| < max(dif_zero_min_pct*price, dif_zero_atr_mult*ATR)
3. MACD转向: 最近 macd_turn_window 根 HIST 由负转正(多头)/由正转负(空头)
4. 多级别共振: 大级别K线方向一致(用close_time对齐防前视)
"""

from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd

from .config import KineticConfig


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)
    up = high - prev_high
    down = prev_low - low
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=close.index)
    minus_dm = pd.Series(minus_dm, index=close.index)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_ = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_.replace(0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


def vol_confirm(volume: pd.Series, period: int = 20, ratio: float = 1.2) -> pd.Series:
    ma = volume.rolling(period, min_periods=1).mean()
    return (volume > ma * ratio).astype(int)


def _hist_turn_up(hist: pd.Series, window: int) -> pd.Series:
    """最近 window 根内 HIST 由负转正(多头MACD转向)。"""
    cond = pd.Series(False, index=hist.index)
    for k in range(1, window + 1):
        prev_neg = hist.shift(k) < 0
        # 当前及之后至少一根为正
        any_pos = pd.Series(False, index=hist.index)
        for j in range(0, k):
            any_pos = any_pos | (hist.shift(j) > 0)
        cond = cond | (prev_neg & any_pos)
    return cond


def _hist_turn_down(hist: pd.Series, window: int) -> pd.Series:
    """最近 window 根内 HIST 由正转负(空头MACD转向)。"""
    cond = pd.Series(False, index=hist.index)
    for k in range(1, window + 1):
        prev_pos = hist.shift(k) > 0
        any_neg = pd.Series(False, index=hist.index)
        for j in range(0, k):
            any_neg = any_neg | (hist.shift(j) < 0)
        cond = cond | (prev_pos & any_neg)
    return cond


def zero_axis_pattern(
    df: pd.DataFrame,
    cfg: KineticConfig,
    tf_aligned: Optional[dict] = None,
) -> pd.DataFrame:
    """在 df 上计算归零轴4条件，返回增强后的 df。

    df 必须包含列: open/high/low/close/volume/close_time(UTC datetime)
    tf_aligned: {interval: DataFrame[close_time, bull, bear]} 大级别共振状态(已对齐防前视)
                bull/bear 表示该大级别在主bar开盘前最近收盘K线方向
    """
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    vol = out["volume"]

    ema52 = ema(close, cfg.ema_period)
    dif, dea, hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr_ = atr(high, low, close, cfg.atr_period)
    adx_ = adx(high, low, close, cfg.adx_period)
    vol_ma = vol.rolling(cfg.vol_ma_period, min_periods=1).mean()

    # 条件1: 价格贴近 EMA52
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    cond1 = price_dev < cfg.price_dev_threshold

    # 条件2: DIF 归零动态阈值 |DIF| < max(pct*price, mult*ATR)
    dif_norm = dif.abs()
    thr = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr_)
    cond2 = dif_norm < thr

    # 条件3: MACD 转向
    turn_up = _hist_turn_up(hist, cfg.macd_turn_window)
    turn_down = _hist_turn_down(hist, cfg.macd_turn_window)

    # 条件4: 多级别共振(若启用且提供 tf_aligned)
    concord_long = pd.Series(True, index=out.index)
    concord_short = pd.Series(True, index=out.index)
    if cfg.tf_concordance_need and tf_aligned:
        for iv, tdf in tf_aligned.items():
            if tdf is None or len(tdf) == 0:
                continue
            # 主bar开盘前已收盘的大级别K线方向
            # tf_aligned 已按 close_time 对齐到主bar(见 signals._concordance_aligned)
            bull = tdf["bull"].reindex(out.index).fillna(False).astype(bool)
            bear = tdf["bear"].reindex(out.index).fillna(False).astype(bool)
            concord_long = concord_long & bull
            concord_short = concord_short & bear
    elif cfg.tf_concordance_need and not tf_aligned:
        # 要求共振但无大级别数据 -> 视为不成立(避免假信号)
        concord_long = pd.Series(False, index=out.index)
        concord_short = pd.Series(False, index=out.index)

    # 0号K线竭尽: 最近 exh_window 根内出现极值反转
    roll_high = high.rolling(cfg.exh_window, min_periods=2).max()
    roll_low = low.rolling(cfg.exh_window, min_periods=2).min()
    exh_long = (low <= roll_low) & (close > low)  # 多头竭尽: 创窗内新低后收回
    exh_short = (high >= roll_high) & (close < high)  # 空头竭尽: 创窗内新高后收回

    # 量价确认
    vol_ok = (vol > vol_ma * cfg.vol_ratio_threshold).astype(int)

    # 归零轴4条件合一
    za_long = cond1 & cond2 & turn_up & concord_long
    za_short = cond1 & cond2 & turn_down & concord_short

    out["ema52"] = ema52
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["atr"] = atr_
    out["adx"] = adx_
    out["price_dev"] = price_dev
    out["dif_norm"] = dif_norm
    out["vol_confirm"] = vol_ok
    out["exh_long"] = exh_long.astype(int)
    out["exh_short"] = exh_short.astype(int)
    out["zero_axis_long"] = za_long.astype(int)
    out["zero_axis_short"] = za_short.astype(int)
    return out


def compute_all(
    df: pd.DataFrame,
    cfg: KineticConfig,
    tf_aligned: Optional[dict] = None,
) -> pd.DataFrame:
    """计算全部动能指标列(供signals使用)。"""
    return zero_axis_pattern(df, cfg, tf_aligned=tf_aligned)


def calibrate_thresholds(
    df: pd.DataFrame,
    cfg: KineticConfig,
    price_dev_quantile: float = 0.25,
    dif_norm_quantile: float = 0.20,
) -> KineticConfig:
    """样本内标定: 用 price_dev 25th 分位 / dif_norm 20th 分位 替换默认阈值。

    返回新的 KineticConfig(不修改原对象)，且只降低阈值(让信号更易触发)，
    或保持原值(若分位高于默认)——这里采用直接替换为分位值的标准做法。
    """
    new_cfg = replace(cfg)
    if "price_dev" in df.columns and len(df) > 0:
        pd_q = df["price_dev"].dropna().quantile(price_dev_quantile)
        if pd.notna(pd_q) and pd_q > 0:
            new_cfg.price_dev_threshold = float(pd_q)
    if "dif_norm" in df.columns and len(df) > 0:
        # dif_norm 是绝对值，需要归一化到价格比例
        if "close" in df.columns:
            ratio = (df["dif_norm"] / df["close"].replace(0, np.nan)).dropna()
            dn_q = ratio.quantile(dif_norm_quantile)
            if pd.notna(dn_q) and dn_q > 0:
                new_cfg.dif_zero_min_pct = float(dn_q)
    return new_cfg
