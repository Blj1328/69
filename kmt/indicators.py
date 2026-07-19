"""
kmt/indicators.py
宋健毅 K线动能理论 - 指标层
spec-compliant:
- KineticConfig 全部spec参数
- zero_axis_pattern 四条件
- calibrate_thresholds 样本内分位标定
- compute_all 产出 price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class KineticConfig:
    # EMA / MACD
    ema_period: int = 52
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # 归零轴四条件参数
    price_dev_threshold: float = 0.025       # 价格贴近EMA52 偏差<2.5%
    dif_zero_min_pct: float = 0.0015         # DIF归零下限: 0.15% × 价
    dif_zero_atr_mult: float = 0.5           # DIF归零下限: 0.5 × ATR
    macd_turn_window: int = 3                # MACD转向窗口(最近3根HIST由负转正/由正转负)
    tf_concordance_need: bool = True         # 是否要求多级别共振
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)  # 大级别共振周期
    exh_window: int = 8                      # 0号K线竭尽回看窗口

    # 标定后的动态阈值(由 calibrate_thresholds 写入)
    price_dev_calibrated: float | None = None
    dif_norm_calibrated: float | None = None

    # ADX / ATR
    adx_period: int = 14
    atr_period: int = 14
    vol_ma_period: int = 20


# ---------------------------------------------------------------------------
# 基础指标
# ---------------------------------------------------------------------------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0  # MACD柱 = (DIF-DEA)*2 (国内惯例)
    return dif, dea, hist


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    tr = atr(high, low, close, period)
    atr_smooth = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_smooth
    minus_di = 100 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


# ---------------------------------------------------------------------------
# 0号K线竭尽 (exhaustion)
# ---------------------------------------------------------------------------
def _exhaustion_long(hist: pd.Series, low: pd.Series, window: int) -> pd.Series:
    """
    多头竭尽: 最近window根内
    - 出现过HIST为负(下跌动能)
    - 当前HIST回升(由深负向0) - hist.diff()>0
    - 价格接近窗口低点(在最低价附近20%区间)
    """
    hist_diff = hist.diff()
    roll_min_low = low.rolling(window).min()
    # 价格距窗口低点的距离比例
    dist_to_low = (low - roll_min_low) / roll_min_low.replace(0, np.nan)
    # 历史窗口内曾出现HIST<0
    had_neg_hist = (hist.rolling(window).min() < 0).fillna(False)
    # 当前HIST回升
    hist_rising = (hist_diff > 0).fillna(False)
    # 价格接近低点(<=20%上方)
    near_low = (dist_to_low <= 0.20).fillna(False)
    return (had_neg_hist & hist_rising & near_low).astype(int)


def _exhaustion_short(hist: pd.Series, high: pd.Series, window: int) -> pd.Series:
    """
    空头竭尽: 最近window根内
    - 出现过HIST为正(上涨动能)
    - 当前HIST回落(由深正向0) - hist.diff()<0
    - 价格接近窗口高点(在最高价附近20%区间)
    """
    hist_diff = hist.diff()
    roll_max_high = high.rolling(window).max()
    dist_to_high = (roll_max_high - high) / roll_max_high.replace(0, np.nan)
    had_pos_hist = (hist.rolling(window).max() > 0).fillna(False)
    hist_falling = (hist_diff < 0).fillna(False)
    near_high = (dist_to_high <= 0.20).fillna(False)
    return (had_pos_hist & hist_falling & near_high).astype(int)


# ---------------------------------------------------------------------------
# 归零轴四条件
# ---------------------------------------------------------------------------
def zero_axis_pattern(
    close: pd.Series,
    ema52: pd.Series,
    dif: pd.Series,
    hist: pd.Series,
    atr_val: pd.Series,
    cfg: KineticConfig,
    concordance: pd.Series | None = None,
) -> pd.Series:
    """
    归零轴四条件:
    1. 价格贴近EMA52: |close-ema52|/close < price_dev_threshold
    2. DIF归零动态阈值: |dif| < max(dif_zero_min_pct*close, dif_zero_atr_mult*atr)
    3. MACD转向: 最近macd_turn_window根内HIST由负转正或由正转负
    4. 多级别共振: 与tf_concordance_intervals大级别同向
    """
    # 1. 价格贴近EMA52
    price_dev = (close - ema52).abs() / close
    cond1 = price_dev < (cfg.price_dev_calibrated or cfg.price_dev_threshold)

    # 2. DIF归零动态阈值
    dif_thresh = np.maximum(cfg.dif_zero_min_pct * close, cfg.dif_zero_atr_mult * atr_val)
    cond2 = dif.abs() < dif_thresh

    # 3. MACD转向: 最近 macd_turn_window 根内 HIST 符号变化
    sign_hist = np.sign(hist)
    # 在过去 window 根内是否发生过符号变化(0->非0也算)
    cur_sign = sign_hist
    past_sign = sign_hist.shift(cfg.macd_turn_window)
    # 至少有一个非零符号且当前与window根前不同
    sign_change = (cur_sign != past_sign) & (cur_sign != 0) & (past_sign != 0)
    # 进一步: 最近window根内任一根与前一根符号不同(更鲁棒)
    for k in range(1, cfg.macd_turn_window + 1):
        prev = sign_hist.shift(k)
        sign_change = sign_change | ((cur_sign != prev) & (cur_sign != 0) & (prev != 0))
    cond3 = sign_change.fillna(False)

    # 4. 多级别共振
    if cfg.tf_concordance_need and concordance is not None:
        cond4 = concordance.reindex(close.index).fillna(False).astype(bool)
    else:
        cond4 = pd.Series(True, index=close.index)

    return (cond1 & cond2 & cond3 & cond4).astype(int)


# ---------------------------------------------------------------------------
# 多级别共振(防前视)
# ---------------------------------------------------------------------------
def build_concordance(
    main_df: pd.DataFrame,
    higher_dfs: dict[str, pd.DataFrame],
    cfg: KineticConfig,
) -> pd.Series:
    """
    对每个主周期bar, 用 close_time 的 np.searchsorted 对齐大级别K线,
    只使用主bar开盘前已收盘的大级别K线(防前视)。

    higher_dfs: {interval: df}, 每个df包含 open_time/close_time/close/ema52/dif等列
    返回 bool Series, 表示主bar是否与所有大级别同向(均看多或均看空)
    """
    idx = main_df.index
    out = pd.Series(True, index=idx)
    if not higher_dfs:
        return out

    main_close_time = main_df["close_time"].values if "close_time" in main_df else idx.values

    for itv, hdf in higher_dfs.items():
        if hdf is None or len(hdf) == 0:
            continue
        h_close_time = hdf["close_time"].values
        h_ema = hdf["ema52"].values
        h_close = hdf["close"].values

        # 对每个主bar close_time, 找到大级别中 close_time <= main_close_time 的最后一个
        # searchsorted(side='right')-1 给出 <= 的最后一个索引
        pos = np.searchsorted(h_close_time, main_close_time, side="right") - 1
        aligned_ema = np.where(pos >= 0, h_ema[np.clip(pos, 0, len(h_ema) - 1)], np.nan)
        aligned_close = np.where(pos >= 0, h_close[np.clip(pos, 0, len(h_close) - 1)], np.nan)
        pos_valid = pos >= 0
        # 大级别方向: close > ema52 -> 多头; close < ema52 -> 空头
        h_dir = np.where(aligned_close > aligned_ema, 1,
                         np.where(aligned_close < aligned_ema, -1, 0))

        # 主周期方向(用主bar的close vs ema52)
        m_ema = main_df["ema52"].values
        m_close = main_df["close"].values
        m_dir = np.where(m_close > m_ema, 1,
                         np.where(m_close < m_ema, -1, 0))

        agree = (h_dir == m_dir) & (h_dir != 0) & (m_dir != 0) & pos_valid
        out = out & pd.Series(agree, index=idx)

    return out


# ---------------------------------------------------------------------------
# 主计算入口
# ---------------------------------------------------------------------------
def compute_all(df: pd.DataFrame, cfg: KineticConfig, higher_dfs: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """
    在 df 上计算所有指标. df需含 open/high/low/close/volume/close_time 列.
    返回新增列:
        ema52, dif, dea, hist, atr, adx, vol_ma,
        price_dev, dif_norm, vol_confirm,
        exh_long, exh_short, concordance, zero_axis
    """
    out = df.copy()
    out["ema52"] = ema(out["close"], cfg.ema_period)
    out["dif"], out["dea"], out["hist"] = macd(out["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    out["atr"] = atr(out["high"], out["low"], out["close"], cfg.atr_period)
    out["adx"] = adx(out["high"], out["low"], out["close"], cfg.adx_period)
    out["vol_ma"] = out["volume"].rolling(cfg.vol_ma_period).mean()

    # 派生归一化量
    out["price_dev"] = (out["close"] - out["ema52"]).abs() / out["close"]
    out["dif_norm"] = out["dif"].abs() / out["close"]
    out["vol_confirm"] = (out["volume"] > out["vol_ma"]).astype(int)

    # 0号K线竭尽
    out["exh_long"] = _exhaustion_long(out["hist"], out["low"], cfg.exh_window)
    out["exh_short"] = _exhaustion_short(out["hist"], out["high"], cfg.exh_window)

    # 多级别共振(防前视)
    if higher_dfs is not None and cfg.tf_concordance_need:
        # 为大级别也计算ema52
        hd = {}
        for k, v in higher_dfs.items():
            if v is None or len(v) == 0:
                continue
            v2 = v.copy()
            v2["ema52"] = ema(v2["close"], cfg.ema_period)
            hd[k] = v2
        out["concordance"] = build_concordance(out, hd, cfg)
    else:
        out["concordance"] = True

    # 归零轴四条件
    out["zero_axis"] = zero_axis_pattern(
        out["close"], out["ema52"], out["dif"], out["hist"], out["atr"], cfg,
        concordance=out["concordance"] if isinstance(out["concordance"], pd.Series) else None,
    )

    return out


# ---------------------------------------------------------------------------
# 样本内分位标定
# ---------------------------------------------------------------------------
def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig) -> KineticConfig:
    """
    样本内标定:
    - price_dev_threshold <- 25th 分位 (取较紧者: min(spec默认, 分位))
    - dif_norm_calibrated <- 20th 分位
    写回 cfg 并返回.
    """
    if "price_dev" in df and len(df["price_dev"].dropna()) > 0:
        q25 = float(df["price_dev"].dropna().quantile(0.25))
        # 取分位与spec默认中较紧的(更小) -- 偏严防误信号
        cfg.price_dev_calibrated = min(q25, cfg.price_dev_threshold)
    if "dif_norm" in df and len(df["dif_norm"].dropna()) > 0:
        cfg.dif_norm_calibrated = float(df["dif_norm"].dropna().quantile(0.20))
    return cfg
