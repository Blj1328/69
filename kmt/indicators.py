"""Kinetic Momentum Theory indicators (spec-compliant).

宋健毅 K线动能理论 - 指标层
- MACD (DIF/DEA/HIST)
- EMA52 动能平衡线
- ATR / ADX
- 归零轴 zero_axis_pattern (4条件合取)
- 0号K线 exhaustion_pattern
- calibrate_thresholds: 样本内分位标定
- compute_all: 一次性产出 price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short/zero_axis
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional
import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    """动能指标配置 (spec compliant)."""
    # 归零轴相关
    ema_period: int = 52
    price_dev_threshold: float = 0.025       # 价格贴近EMA52阈值
    dif_zero_min_pct: float = 0.0015         # DIF归零最小阈值(价格的0.15%)
    dif_zero_atr_mult: float = 0.5           # DIF归零 ATR乘数
    macd_turn_window: int = 3                # MACD转向窗口
    tf_concordance_need: bool = True         # 是否需要多级别共振
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    exh_window: int = 8                      # 0号K线竭尽窗口
    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # 波动率/趋势
    atr_period: int = 14
    adx_period: int = 14
    vol_ma_period: int = 20


def ema(series: pd.Series, period: int) -> pd.Series:
    """EMA, adjust=False 复用前值."""
    return series.ewm(span=period, adjust=False).mean()


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """标准MACD. DIF=EMA(fast)-EMA(slow), DEA=EMA(DIF,signal), HIST=(DIF-DEA)*2."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2  # 中国式MACD柱状
    return dif, dea, hist


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder ATR."""
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder ADX."""
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    atr = compute_atr(high, low, close, period)
    plus_di = 100 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx


def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig) -> pd.Series:
    """归零轴 4条件合取 (主交易形态).

    1. 价格贴近EMA52: |price_dev| < price_dev_threshold
    2. DIF归零: |DIF| < max(dif_zero_min_pct*price, dif_zero_atr_mult*ATR)
    3. MACD转向: 最近 macd_turn_window 根 HIST 发生符号反转(由负转正或由正转负)
    4. 多级别共振: df含'concordance'列则用之, 否则True
    """
    price = df['close']
    dif = df['dif']
    atr = df['atr']
    hist = df['hist']
    ema52 = df['ema52']

    price_dev = (price - ema52) / ema52
    c1 = price_dev.abs() < cfg.price_dev_threshold

    dyn_thr = pd.concat(
        [cfg.dif_zero_min_pct * price, cfg.dif_zero_atr_mult * atr],
        axis=1
    ).max(axis=1)
    c2 = dif.abs() < dyn_thr

    # condition 3: 最近 N 根 HIST 符号反转
    sign_arr = np.sign(hist.fillna(0).values)
    n = cfg.macd_turn_window
    c3_arr = np.zeros(len(sign_arr), dtype=bool)
    for i in range(1, n + 1):
        if i >= len(sign_arr):
            break
        prev = sign_arr[:-i]
        cur = sign_arr[i:]
        cond = (cur != 0) & (prev != 0) & (cur * prev < 0)
        c3_arr[i:] |= cond
    c3 = pd.Series(c3_arr, index=df.index)

    if 'concordance' in df.columns:
        c4 = df['concordance'].fillna(False).astype(bool)
    else:
        c4 = pd.Series(True, index=df.index)

    result = (c1 & c2 & c3 & c4).fillna(False)
    return result


def exhaustion_pattern(hist: pd.Series, window: int) -> Tuple[pd.Series, pd.Series]:
    """0号K线竭尽形态.

    多头竭尽(空头动能耗尽,准备做多): HIST是window内最低且开始上升(从负向0)
    空头竭尽(多头动能耗尽,准备做空): HIST是window内最高且开始下降(从正向0)
    """
    roll_min = hist.rolling(window).min()
    roll_max = hist.rolling(window).max()
    exh_long = (hist == roll_min) & (hist > hist.shift(1)) & (hist < 0)
    exh_short = (hist == roll_max) & (hist < hist.shift(1)) & (hist > 0)
    return exh_long.fillna(False), exh_short.fillna(False)


def vol_confirm(volume: pd.Series, period: int = 20) -> pd.Series:
    """量价确认: 当前成交量 > N日均量."""
    vol_ma = volume.rolling(period).mean()
    return (volume > vol_ma).fillna(False)


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    """一次性计算所有指标列. 要求df含 open/high/low/close/volume/close_time."""
    out = df.copy()
    close = out['close']

    out['ema52'] = ema(close, cfg.ema_period)
    dif, dea, hist = compute_macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    out['dif'] = dif
    out['dea'] = dea
    out['hist'] = hist
    out['atr'] = compute_atr(out['high'], out['low'], close, cfg.atr_period)
    out['adx'] = compute_adx(out['high'], out['low'], close, cfg.adx_period)

    out['price_dev'] = (close - out['ema52']) / out['ema52']
    out['dif_norm'] = dif / close  # 价格归一化的DIF

    out['vol_confirm'] = vol_confirm(out['volume'], cfg.vol_ma_period)

    exh_long, exh_short = exhaustion_pattern(hist, cfg.exh_window)
    out['exh_long'] = exh_long
    out['exh_short'] = exh_short

    # 宋健毅0号K线+3号K线 动能底线
    kf_long, kf_short, zk_long, zk_short = compute_kinetic_floor(out, zero_lookback=3)
    out['kinetic_floor_long'] = kf_long
    out['kinetic_floor_short'] = kf_short
    out['zero_kbar_long'] = zk_long
    out['zero_kbar_short'] = zk_short

    # zero_axis 默认不带concordance; signals.py会注入concordance后重算
    out['zero_axis'] = zero_axis_pattern(out, cfg)
    return out


def compute_kinetic_floor(df: pd.DataFrame, zero_lookback: int = 3):
    """宋健毅0号K线+3号K线 动能底线 (真实理论定义).

    0号K线 (要求趋势上下文, 避免在错误regime触发):
      - 多头(上涨动能停滞): 前一根创近3根新高(局部上涨) 且 当前high < 前一根high
      - 空头(下跌动能停滞): 前一根创近3根新低(局部下跌) 且 当前low  > 前一根low
    3号K线: 从0号K线往前数第 zero_lookback 根 (默认3)
    动能底线:
      - 多头 = 3号K线最低价 (主力成本, 跌破=多头衰竭)
      - 空头 = 3号K线最高价 (套牢盘压力, 突破=空头衰竭)
    底线只向有利方向trail(多头只上移/空头只下移), 且必须满足:
      - 多头底线 < 当前close (否则视为stale, 置NaN)
      - 空头底线 > 当前close (否则视为stale, 置NaN)

    返回: (kinetic_floor_long, kinetic_floor_short, zero_kbar_long, zero_kbar_short)
    """
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    close = df['close'].values.astype(float)
    n = len(high)

    zk_long = np.zeros(n, dtype=bool)
    zk_short = np.zeros(n, dtype=bool)
    for i in range(max(zero_lookback, 3), n):
        # 多头0号K线: 前3根最高=high[i-1] (局部上涨) 且 当前高点未创新高
        prev3_max_high = max(high[i - 3], high[i - 2], high[i - 1])
        if high[i - 1] == prev3_max_high and high[i] < high[i - 1]:
            zk_long[i] = True
        # 空头0号K线: 前3根最低=low[i-1] (局部下跌) 且 当前低点未创新低
        prev3_min_low = min(low[i - 3], low[i - 2], low[i - 1])
        if low[i - 1] == prev3_min_low and low[i] > low[i - 1]:
            zk_short[i] = True

    kf_long = np.full(n, np.nan)
    kf_short = np.full(n, np.nan)
    cur_long = np.nan
    cur_short = np.nan
    for i in range(n):
        if zk_long[i] and i >= zero_lookback:
            new_kf = low[i - zero_lookback]
            # 多头底线只上移
            if np.isnan(cur_long) or new_kf > cur_long:
                cur_long = new_kf
        if zk_short[i] and i >= zero_lookback:
            new_kf = high[i - zero_lookback]
            # 空头警戒线只下移
            if np.isnan(cur_short) or new_kf < cur_short:
                cur_short = new_kf
        # Sanity check: 底线必须在正确方位, 否则视为stale
        if not np.isnan(cur_long) and cur_long >= close[i]:
            kf_long[i] = np.nan
        else:
            kf_long[i] = cur_long
        if not np.isnan(cur_short) and cur_short <= close[i]:
            kf_short[i] = np.nan
        else:
            kf_short[i] = cur_short

    return (
        pd.Series(kf_long, index=df.index, name='kinetic_floor_long'),
        pd.Series(kf_short, index=df.index, name='kinetic_floor_short'),
        pd.Series(zk_long, index=df.index, name='zero_kbar_long'),
        pd.Series(zk_short, index=df.index, name='zero_kbar_short'),
    )


def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                         price_dev_quantile: float = 0.25,
                         dif_norm_quantile: float = 0.20) -> KineticConfig:
    """样本内分位标定.

    price_dev_threshold = |price_dev| 的25分位
    dif_zero_min_pct    = |dif_norm| 的20分位
    返回新cfg(不修改原cfg).
    """
    new_cfg = KineticConfig(**{k: v for k, v in cfg.__dict__.items()})
    pd_abs = df['price_dev'].abs().dropna()
    dn_abs = df['dif_norm'].abs().dropna()
    if len(pd_abs) > 10:
        new_cfg.price_dev_threshold = float(pd_abs.quantile(price_dev_quantile))
    if len(dn_abs) > 10:
        new_cfg.dif_zero_min_pct = float(dn_abs.quantile(dif_norm_quantile))
    return new_cfg
