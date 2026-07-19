"""kmt.indicators - 宋健毅K线动能理论指标 (spec-compliant)。

核心概念:
- 零轴 (zero axis): 价格 EMA52 + MACD DIF 归零, 表示多空动能均衡
- 0号K线 (zero bar): 价格贴近EMA52 且 DIF 归零的那根K线
- 动能底线 (kinetic baseline): 趋势运行中由最近一个零轴/震荡极值构成的保护线
- 0号K线竭尽: 在零轴附近出现的量价/MACD转向信号, 标志动能转折

zero_axis_pattern 4 条件 (conjunction):
  C1 价格贴近EMA52: price_dev = |close - ema52|/ema52 < price_dev_threshold (默认2.5%)
  C2 DIF归零动态阈值: |DIF| < max(dif_zero_min_pct * price, dif_zero_atr_mult * ATR)
     使用 max(0.15%×价, 0.5×ATR) 以适应不同波动率
  C3 MACD转向: 最近 macd_turn_window(3) 根 HIST 由负转正(做多) 或 由正转负(做空)
  C4 多级别共振: 主周期与更大级别(默认1d)趋势/动能方向一致
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Sequence, Tuple
import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    """动能理论指标参数 (spec)。"""
    # EMA 与 MACD
    ema_period: int = 52
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # 零轴判定阈值
    price_dev_threshold: float = 0.025      # 价格偏离 EMA52 < 2.5%
    dif_zero_min_pct: float = 0.0015        # DIF 归零最小阈值 (0.15% × 价)
    dif_zero_atr_mult: float = 0.5          # DIF 归零 ATR 倍数 (0.5 × ATR)
    macd_turn_window: int = 3               # MACD 转向窗口
    # 多级别共振
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    # 竭尽窗口
    exh_window: int = 8
    # ATR / ADX
    atr_period: int = 14
    adx_period: int = 14
    vol_ma_period: int = 20
    # 标定后覆写 (None 时使用静态阈值)
    price_dev_threshold_cal: float = None       # type: ignore[assignment]
    dif_zero_min_pct_cal: float = None          # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 基础指标
# ---------------------------------------------------------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """返回 (DIF, DEA, HIST)。"""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0  # 国内习惯 ×2
    return dif, dea, hist


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """简化 ADX。"""
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_.replace(0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


# ---------------------------------------------------------------------------
# 复合指标
# ---------------------------------------------------------------------------

def zero_axis_pattern(df: pd.DataFrame, cfg: KineticConfig,
                      higher_tf_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """在 df 上计算 4 条件的零轴/0号K线模式。

    df 必须含 open/high/low/close/volume 列。
    higher_tf_df 是大级别(如1d)的OHLCV, 用于共振检测; 若 cfg.tf_concordance_need=False 则跳过。

    返回的 df 新增列:
        price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short,
        za_long, za_short (4条件合一的多/空零轴信号)
    """
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    vol = out["volume"]

    # 基础指标
    ema52 = ema(close, cfg.ema_period)
    dif, dea, hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    atr_ = atr(high, low, close, cfg.atr_period)
    adx_ = adx(high, low, close, cfg.adx_period)
    vol_ma = vol.rolling(cfg.vol_ma_period, min_periods=1).mean()

    out["ema52"] = ema52
    out["dif"] = dif
    out["dea"] = dea
    out["hist"] = hist
    out["atr"] = atr_
    out["adx"] = adx_
    out["vol_ma"] = vol_ma

    # C1 价格贴近EMA52
    price_dev = (close - ema52).abs() / ema52.replace(0, np.nan)
    out["price_dev"] = price_dev

    # C2 DIF归零动态阈值
    dif_norm = dif.abs() / close.replace(0, np.nan)
    out["dif_norm"] = dif_norm

    pdt = cfg.price_dev_threshold_cal if cfg.price_dev_threshold_cal is not None else cfg.price_dev_threshold
    dzt_pct = cfg.dif_zero_min_pct_cal if cfg.dif_zero_min_pct_cal is not None else cfg.dif_zero_min_pct

    # 动态阈值: max(dif_zero_min_pct * price, dif_zero_atr_mult * ATR)
    # 注意: DIF 与 ATR 量纲不同 (DIF 是价格差, ATR 是价格区间), 两者都按 "价格量纲" 使用
    dif_zero_thresh = np.maximum(dzt_pct * close, cfg.dif_zero_atr_mult * atr_)

    c1 = price_dev < pdt
    c2 = dif.abs() < dif_zero_thresh

    # C3 MACD转向: 最近 macd_turn_window 根 HIST 由负转正(多) / 由正转负(空)
    # 检测 hist 在过去 w 根内是否发生符号反转
    w = cfg.macd_turn_window
    hist_pos = hist > 0
    hist_neg = hist < 0
    # 由负转正: 当前为正, 且过去 w 根中至少有一根为负
    turn_long = hist_pos & (hist_neg.rolling(w, min_periods=2).max().fillna(0) > 0)
    turn_short = hist_neg & (hist_pos.rolling(w, min_periods=2).max().fillna(0) > 0)
    c3_long = turn_long
    c3_short = turn_short

    # C4 多级别共振: 大级别趋势方向
    if cfg.tf_concordance_need and higher_tf_df is not None:
        out["concord_long"], out["concord_short"] = _compute_concordance(
            out.index, higher_tf_df, cfg
        )
    else:
        # 不需要共振时, 默认满足
        out["concord_long"] = pd.Series(True, index=out.index)
        out["concord_short"] = pd.Series(True, index=out.index)

    # 量价确认: 当前 volume > vol_ma
    out["vol_confirm"] = vol > vol_ma

    # 竭尽模式: 在零轴附近出现量价/MACD转向信号
    # exh_long: 价格在EMA52上方小幅回落+DIF归零+HIST由正转负(多头动能竭尽, 准备做空)
    # exh_short: 价格在EMA52下方小幅反弹+DIF归零+HIST由负转正(空头动能竭尽, 准备做多)
    # 这里 exh_long/exh_short 表示 "做多/做空入场点" 的竭尽信号
    exh_long = c1 & c2 & turn_long & (vol > vol_ma)  # 多头入场: 空头动能竭尽转多
    exh_short = c1 & c2 & turn_short & (vol > vol_ma)  # 空头入场: 多头动能竭尽转空
    out["exh_long"] = exh_long
    out["exh_short"] = exh_short

    # 4条件合一
    out["za_long"] = c1 & c2 & c3_long & out["concord_long"]
    out["za_short"] = c1 & c2 & c3_short & out["concord_short"]

    return out


def _compute_concordance(main_index: pd.DatetimeIndex,
                         higher_tf_df: pd.DataFrame,
                         cfg: KineticConfig) -> Tuple[pd.Series, pd.Series]:
    """大级别共振: 用 close_time 的 np.searchsorted 防前视。

    只使用主bar开盘前已收盘的大级别K线。
    main_index 假设是 close_time (主bar收盘时刻)。
    higher_tf_df 的 index 为大级别K线 close_time。
    """
    ht_close = higher_tf_df["close"]
    ht_dif, _, _ = macd(ht_close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    ht_ema = ema(ht_close, cfg.ema_period)

    # 大级别 trend_long: close > ema 且 dif > 0
    ht_trend_long = (ht_close > ht_ema) & (ht_dif > 0)
    ht_trend_short = (ht_close < ht_ema) & (ht_dif < 0)

    ht_times = ht_close.index.values  # 大级别K线 close_time (numpy datetime64)
    main_times = main_index.values

    # 对每个主bar close_time t, 找到 close_time <= t 的最后一根大级别K线
    # searchsorted(side='right') 返回第一个 > t 的位置, -1 即为最后一个 <= t
    idx = np.searchsorted(ht_times, main_times, side="right") - 1
    valid = idx >= 0

    concord_long = pd.Series(False, index=main_index)
    concord_short = pd.Series(False, index=main_index)
    ht_trend_long_vals = ht_trend_long.values
    ht_trend_short_vals = ht_trend_short.values

    for i, j in enumerate(idx):
        if valid[i]:
            concord_long.iloc[i] = bool(ht_trend_long_vals[j])
            concord_short.iloc[i] = bool(ht_trend_short_vals[j])

    return concord_long, concord_short


# ---------------------------------------------------------------------------
# 标定
# ---------------------------------------------------------------------------

def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig,
                         price_dev_quantile: float = 0.25,
                         dif_norm_quantile: float = 0.20) -> KineticConfig:
    """样本内标定: 用 price_dev 25th 分位 / dif_norm 20th 分位作为阈值。

    返回新的 KineticConfig (不修改原 cfg)。
    若样本内分位值过小, 使用静态阈值作为下界。
    """
    new_cfg = KineticConfig(
        ema_period=cfg.ema_period,
        macd_fast=cfg.macd_fast,
        macd_slow=cfg.macd_slow,
        macd_signal=cfg.macd_signal,
        price_dev_threshold=cfg.price_dev_threshold,
        dif_zero_min_pct=cfg.dif_zero_min_pct,
        dif_zero_atr_mult=cfg.dif_zero_atr_mult,
        macd_turn_window=cfg.macd_turn_window,
        tf_concordance_need=cfg.tf_concordance_need,
        tf_concordance_intervals=cfg.tf_concordance_intervals,
        exh_window=cfg.exh_window,
        atr_period=cfg.atr_period,
        adx_period=cfg.adx_period,
        vol_ma_period=cfg.vol_ma_period,
    )

    if "price_dev" in df.columns and len(df) > 0:
        pd_q = float(np.nanquantile(df["price_dev"].values, price_dev_quantile))
        # 不超过静态阈值, 避免过度放宽
        new_cfg.price_dev_threshold_cal = min(pd_q, cfg.price_dev_threshold) if not np.isnan(pd_q) else cfg.price_dev_threshold

    if "dif_norm" in df.columns and len(df) > 0:
        dn_q = float(np.nanquantile(df["dif_norm"].values, dif_norm_quantile))
        new_cfg.dif_zero_min_pct_cal = min(dn_q, cfg.dif_zero_min_pct) if not np.isnan(dn_q) else cfg.dif_zero_min_pct

    return new_cfg


# ---------------------------------------------------------------------------
# 全量计算
# ---------------------------------------------------------------------------

def compute_all(df: pd.DataFrame, cfg: KineticConfig,
                higher_tf_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """一次性产出所有 spec 列。

    输出列: price_dev, dif_norm, atr, adx, vol_confirm, exh_long, exh_short,
            za_long, za_short, ema52, dif, dea, hist, vol_ma,
            concord_long, concord_short (若启用共振)
    """
    return zero_axis_pattern(df, cfg, higher_tf_df=higher_tf_df)


if __name__ == "__main__":
    # 简单烟雾测试
    np.random.seed(0)
    n = 500
    idx = pd.date_range("2024-01-01", periods=n, freq="4h")
    px = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        "open": px, "high": px + 1, "low": px - 1, "close": px,
        "volume": np.random.rand(n) * 1000,
    }, index=idx)
    df.index.name = "close_time"

    cfg = KineticConfig()
    out = compute_all(df, cfg, higher_tf_df=None)
    print(out[["price_dev", "dif_norm", "atr", "adx", "vol_confirm", "exh_long", "exh_short", "za_long", "za_short"]].tail(5))
    print("za_long sum:", out["za_long"].sum(), "za_short sum:", out["za_short"].sum())
