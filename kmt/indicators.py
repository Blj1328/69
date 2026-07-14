"""K线动能理论指标模块 (宋健毅《K线动能理论》核心数学化实现)

本模块严格依据宋健毅老师公开理论要点实现:
  1. 0号K线: 上涨中首根高点未创新高的K线 (多头喘息);
            下跌中首根低点未创新低的K线 (空头衰竭)。
  2. 3号K线: 从0号K线向前倒推第3根, 其最低价=上涨动能底线(支撑),
            其最高价=下跌动能警戒线(阻力)。
  3. 归零轴: 动能振荡器(MACD-DIF)的零轴为多空分水岭。
            "归零轴形态"=趋势中动能回踩零轴后重新转折, 属于顺势二次启动点。
  4. 动能背离: 价格新高/新低而动能未同步 => 转折预警。
  5. 量能配合: 突破/跌破需成交量放大确认。

注: 以上为公开理论要点的工程化实现, 不代表原书全部内容, 仅供学习研究。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# 基础指标
# ------------------------------------------------------------------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD: DIF=EMA(fast)-EMA(slow), DEA=EMA(DIF,signal), HIST=DIF-DEA。

    DIF 即本系统的"动能归零轴振荡器", 其零轴为多空分水岭。
    """
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0  # 与常用软件一致, 乘2
    return dif, dea, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ADX 趋势强度指标 (用于过滤震荡市, 落实"仅适用单边趋势"理论要求)。

    ADX > 阈值(常用25) 视为趋势行情, 否则为震荡。
    """
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = atr(df, period)
    atr_ = tr.replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return adx_val


def volume_ma(volume: pd.Series, period: int = 20) -> pd.Series:
    return volume.rolling(period, min_periods=period).mean()


# ------------------------------------------------------------------
# 0号K线 / 3号K线 / 动能底线 / 动能警戒线
# ------------------------------------------------------------------
@dataclass
class KineticConfig:
    trend_confirm_bars: int = 3     # 确认单边趋势所需连续创新高/低K线数
    lookback_offset: int = 3        # 3号K线相对0号K线的回看偏移
    breakout_mode: str = "close"    # close / extreme
    volume_ratio_threshold: float = 1.2
    volume_avg_window: int = 20
    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9
    zero_band: float = 0.0          # 归零轴贴近阈值 (相对价格归一化后)
    atr_period: int = 14


def _higher_highs(high: pd.Series, n: int) -> pd.Series:
    """当前 high 严格大于前 n 根的 high (用于确认上涨趋势)。"""
    cond = np.ones(len(high), dtype=bool)
    arr = high.to_numpy()
    for k in range(1, n + 1):
        cond &= arr > np.roll(arr, k)
    cond[:n] = False
    return pd.Series(cond, index=high.index)


def _lower_lows(low: pd.Series, n: int) -> pd.Series:
    cond = np.ones(len(low), dtype=bool)
    arr = low.to_numpy()
    for k in range(1, n + 1):
        cond &= arr < np.roll(arr, k)
    cond[:n] = False
    return pd.Series(cond, index=low.index)


def detect_kinetic_lines(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """识别 0号/3号K线, 生成上涨动能底线与下跌动能警戒线时间序列。

    返回新增列:
      - is_zero_k_up / is_zero_k_down : 是否为 0号K线
      - kinetic_bottom_line           : 上涨动能底线 (支撑, 前向填充)
      - kinetic_warning_line          : 下跌动能警戒线 (阻力, 前向填充)
      - bottom_active / warning_active: 对应线是否生效
    """
    n = cfg.trend_confirm_bars
    offset = cfg.lookback_offset
    high, low = df["high"], df["low"]

    # 0号K线(上涨): 之前 n 根连续创新高, 当根高点 <= 前根高点 (未创新高)
    prev_trend_up = _higher_highs(high.shift(1), n)
    no_new_high = high <= high.shift(1)
    zero_k_up = prev_trend_up & no_new_high

    # 0号K线(下跌): 之前 n 根连续创新低, 当根低点 >= 前根低点 (未创新低)
    prev_trend_dn = _lower_lows(low.shift(1), n)
    no_new_low = low >= low.shift(1)
    zero_k_down = prev_trend_dn & no_new_low

    idx = np.arange(len(df))
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()

    bottom_line = np.full(len(df), np.nan)
    warning_line = np.full(len(df), np.nan)

    up_idx = np.where(zero_k_up.to_numpy())[0]
    dn_idx = np.where(zero_k_down.to_numpy())[0]

    # 上涨动能底线 = 3号K线(0号向前 offset 根)的最低价
    for i in up_idx:
        j = i - offset
        if j >= 0:
            bottom_line[i] = low_arr[j]
    # 下跌动能警戒线 = 3号K线的最高价
    for i in dn_idx:
        j = i - offset
        if j >= 0:
            warning_line[i] = high_arr[j]

    bottom_s = pd.Series(bottom_line, index=df.index, name="kinetic_bottom_line")
    warning_s = pd.Series(warning_line, index=df.index, name="kinetic_warning_line")
    # 前向填充: 线一旦形成持续生效, 直到被跌破/突破
    bottom_ff = bottom_s.ffill()
    warning_ff = warning_s.ffill()

    out = df.copy()
    out["is_zero_k_up"] = zero_k_up
    out["is_zero_k_down"] = zero_k_down
    out["kinetic_bottom_line"] = bottom_ff
    out["kinetic_warning_line"] = warning_ff
    # 线失效判定: 动能底线被收盘价跌破则失效; 警戒线被收盘价突破则失效
    out["bottom_active"] = bottom_ff.notna() & (df["close"] >= bottom_ff * 0.999)
    out["warning_active"] = warning_ff.notna() & (df["close"] <= warning_ff * 1.001)
    return out


# ------------------------------------------------------------------
# 归零轴形态 (Zero-Axis Pattern)
# ------------------------------------------------------------------
def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """计算归零轴振荡器(MACD-DIF)并识别归零轴形态。

    新增列:
      - dif / dea / hist           : MACD 三线 (DIF=动能归零轴振荡器)
      - dif_norm                   : DIF 归一化到价格 (便于跨标的/跨周期比较)
      - za_above / za_below        : DIF 处于零轴上方/下方
      - za_pullback                : 归零轴回踩 (DIF 由远离零轴回到贴近零轴)
      - za_cross_up / za_cross_dn  : DIF 上穿/下穿零轴
      - golden_cross / death_cross : DIF 上穿/下穿 DEA
      - za_long_signal             : 归零轴做多形态 (回踩+金叉+站上零轴)
      - za_short_signal            : 归零轴做空形态 (反抽+死叉+零轴下方)
    """
    close = df["close"]
    dif, dea, hist = macd(close, cfg.fast_period, cfg.slow_period,
                          cfg.signal_period)

    out = df.copy()
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    # 归一化: DIF / close, 使零轴贴近阈值可跨周期统一
    out["dif_norm"] = dif / close.replace(0, np.nan)

    # 零轴穿越
    za_above = dif > 0
    za_below = dif < 0
    za_cross_up = (dif > 0) & (dif.shift(1) <= 0)
    za_cross_dn = (dif < 0) & (dif.shift(1) >= 0)

    # 金叉/死叉
    golden_cross = (dif > dea) & (dif.shift(1) <= dea.shift(1))
    death_cross = (dif < dea) & (dif.shift(1) >= dea.shift(1))

    # 归零轴回踩: 之前 DIF 显著在零轴一侧, 当前 DIF_norm 绝对值贴近零轴
    band = cfg.zero_band if cfg.zero_band > 0 else 0.0005  # 默认 0.05%
    away = (dif_norm := out["dif_norm"]).abs()
    # 前 N 根 DIF 明显在零轴一侧 (远离), 当根贴近
    prev_side = dif.shift(1)
    pullback = (away <= band) & (prev_side.abs() > band * 3)

    # 归零轴做多形态: 零轴上方(或刚回踩) 出现金叉, 且 DEA/DIF 转向上
    za_long_signal = (
        (golden_cross | (za_cross_up & (dif > dea)))
        & (dif.shift(1) <= dif)  # DIF 转向
        & (out.get("kinetic_bottom_line", pd.Series(True, index=df.index))
           .notna() | (dif > 0))  # 有动能底线保护 或 站上零轴
    )
    # 归零轴做空形态: 零轴下方出现死叉, DIF 转向下
    za_short_signal = (
        (death_cross | (za_cross_dn & (dif < dea)))
        & (dif.shift(1) >= dif)
        & (out.get("kinetic_warning_line", pd.Series(True, index=df.index))
           .notna() | (dif < 0))
    )

    out["za_above"] = za_above
    out["za_below"] = za_below
    out["za_cross_up"] = za_cross_up
    out["za_cross_dn"] = za_cross_dn
    out["golden_cross"] = golden_cross
    out["death_cross"] = death_cross
    out["za_pullback"] = pullback
    out["za_long_signal"] = za_long_signal.fillna(False)
    out["za_short_signal"] = za_short_signal.fillna(False)
    return out


# ------------------------------------------------------------------
# 动能背离
# ------------------------------------------------------------------
def _swing_highs(series: pd.Series, left: int = 3, right: int = 1) -> pd.Series:
    """局部高点序列 (NaN 表示非高点)。"""
    s = series
    is_peak = pd.Series(False, index=s.index)
    for i in range(left, len(s) - right):
        window = s.iloc[i - left:i + right + 1]
        if s.iloc[i] == window.max() and s.iloc[i] > s.iloc[i - 1]:
            is_peak.iloc[i] = True
    return is_peak


def _swing_lows(series: pd.Series, left: int = 3, right: int = 1) -> pd.Series:
    s = series
    is_trough = pd.Series(False, index=s.index)
    for i in range(left, len(s) - right):
        window = s.iloc[i - left:i + right + 1]
        if s.iloc[i] == window.min() and s.iloc[i] < s.iloc[i - 1]:
            is_trough.iloc[i] = True
    return is_trough


def detect_divergence(df: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    """检测动能(DIF)与价格的顶/底背离。

    顶背离: 价格新高, DIF 未新高 => 上涨动能衰竭 (看跌)
    底背离: 价格新低, DIF 未新低 => 下跌动能衰竭 (看涨)
    """
    out = df.copy()
    if "dif" not in df.columns:
        return out
    price = df["close"]
    dif = df["dif"]

    peaks = _swing_highs(price)
    troughs = _swing_lows(price)

    top_div = pd.Series(False, index=df.index)
    bot_div = pd.Series(False, index=df.index)

    peak_idx = np.where(peaks.to_numpy())[0]
    trough_idx = np.where(troughs.to_numpy())[0]

    # 顶背离: 当前高点价格高于上一个高点, 但 DIF 低于上一个高点
    for k in range(1, len(peak_idx)):
        i, j = peak_idx[k], peak_idx[k - 1]
        if i - j > lookback:
            continue
        if price.iloc[i] > price.iloc[j] and dif.iloc[i] < dif.iloc[j]:
            top_div.iloc[i] = True
    # 底背离
    for k in range(1, len(trough_idx)):
        i, j = trough_idx[k], trough_idx[k - 1]
        if i - j > lookback:
            continue
        if price.iloc[i] < price.iloc[j] and dif.iloc[i] > dif.iloc[j]:
            bot_div.iloc[i] = True

    out["top_divergence"] = top_div
    out["bottom_divergence"] = bot_div
    return out


# ------------------------------------------------------------------
# 量能确认
# ------------------------------------------------------------------
def volume_confirm(df: pd.DataFrame, window: int = 20,
                   ratio: float = 1.2) -> pd.DataFrame:
    out = df.copy()
    vma = volume_ma(df["volume"], window)
    out["vol_ma"] = vma
    out["vol_ratio"] = df["volume"] / vma.replace(0, np.nan)
    out["vol_surge"] = (out["vol_ratio"] >= ratio).fillna(False)
    return out


# ------------------------------------------------------------------
# 汇总计算
# ------------------------------------------------------------------
def compute_all(df: pd.DataFrame, cfg: Optional[KineticConfig] = None) -> pd.DataFrame:
    """一次性计算全部 K线动能理论指标。"""
    cfg = cfg or KineticConfig()
    out = detect_kinetic_lines(df, cfg)
    out = zero_axis_pattern(out, cfg)
    out = detect_divergence(out)
    out = volume_confirm(out, cfg.volume_avg_window, cfg.volume_ratio_threshold)
    out["atr"] = atr(out, cfg.atr_period)
    out["adx"] = adx(out, cfg.atr_period)
    return out
