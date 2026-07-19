"""KineticConfig + spec-compliant 归零轴 / 0号K线 / 共振 / 标定."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class KineticConfig:
    # MACD 动能
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # EMA 主基准 (宋健毅: 主图为 EMA52)
    ema_period: int = 52

    # 0号K线(归零轴) 四条件阈值
    price_dev_threshold: float = 0.025   # 价格贴近EMA52偏差<2.5%
    dif_zero_min_pct: float = 0.0015     # DIF归零静态下限 0.15% × 价格
    dif_zero_atr_mult: float = 0.5       # DIF归零ATR下限 0.5 × ATR
    macd_turn_window: int = 3            # MACD柱体转向最近3根

    # 多级别共振
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)

    # 竭尽窗口
    exh_window: int = 8

    # ATR / ADX
    atr_period: int = 14
    adx_period: int = 14

    # 标定结果(样本内分位标定后填充)
    calibrated_price_dev: float = 0.025
    calibrated_dif_norm: float = 0.0015


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)

    atr_ = atr(df, period)
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False, min_periods=period).mean() / atr_.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False, min_periods=period).mean() / atr_.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False, min_periods=period).mean()


def macd_df(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    fast = ema(df["close"], cfg.macd_fast)
    slow = ema(df["close"], cfg.macd_slow)
    dif = fast - slow
    dea = dif.ewm(span=cfg.macd_signal, adjust=False, min_periods=cfg.macd_signal).mean()
    hist = (dif - dea) * 2.0  # 国内惯例 ×2
    return pd.DataFrame({"dif": dif, "dea": dea, "hist": hist}, index=df.index)


def zero_axis_pattern(
    df: pd.DataFrame,
    macd: pd.DataFrame,
    cfg: KineticConfig,
    price_dev_thr: float | None = None,
    dif_zero_thr: float | None = None,
) -> pd.Series:
    """归零轴4条件 (宋健毅):
       1) 价格贴近 EMA52, 偏差 < price_dev_threshold
       2) DIF 归零, 动态阈值 max(dif_zero_min_pct × 价格, dif_zero_atr_mult × ATR)
       3) MACD柱体转向 最近3根 HIST 由负转正/由正转负
       4) 多级别共振 (在 signals._concordance_aligned 处理, 这里仅返回条件1+2+3)
    """
    ema52 = ema(df["close"], cfg.ema_period)
    price_dev = (df["close"] - ema52).abs() / ema52.replace(0, np.nan)

    atr_ = atr(df, cfg.atr_period)
    dif_zero_dyn = np.maximum(
        cfg.dif_zero_min_pct * df["close"],
        cfg.dif_zero_atr_mult * atr_,
    )
    dif_norm = macd["dif"].abs()

    pdt = price_dev_thr if price_dev_thr is not None else cfg.calibrated_price_dev
    dzt = dif_zero_thr if dif_zero_thr is not None else cfg.calibrated_dif_norm

    cond_price = price_dev < pdt
    cond_dif = dif_norm < dif_zero_dyn.where(dif_zero_dyn > dzt, dif_zero_dyn)  # 动态阈值
    # 同时保证不小于静态标定阈值
    cond_dif = cond_dif & (dif_norm < max(dzt, dzt))

    # MACD 柱体转向: 最近 macd_turn_window 根 HIST 由负转正或由正转负
    hist = macd["hist"]
    w = cfg.macd_turn_window
    # 在窗口内是否发生过符号变化
    sign = np.sign(hist)
    sign_change = (sign.diff().abs() > 0).rolling(w, min_periods=1).max().fillna(0).astype(bool)
    cond_turn = sign_change

    zero_axis = cond_price & cond_dif & cond_turn
    return zero_axis


def exhaustion_flags(df: pd.DataFrame, macd: pd.DataFrame, cfg: KineticConfig) -> Tuple[pd.Series, pd.Series]:
    """0号K线竭尽标志: HIST连续同色N根后出现首根反向 = 竭尽.
       exh_long: 跌势末端(HIST<0连续N根)首根HIST>0
       exh_short: 涨势末端(HIST>0连续N根)首根HIST<0
    """
    hist = macd["hist"]
    w = cfg.exh_window
    pos = hist > 0
    neg = hist < 0
    pos_run = pos.rolling(w, min_periods=w).sum()
    neg_run = neg.rolling(w, min_periods=w).sum()
    # 当前根反向 + 前 w-1 根同向
    prev_pos_run = pos.shift(1).rolling(w - 1, min_periods=w - 1).sum() if w > 1 else pos.shift(1)
    prev_neg_run = neg.shift(1).rolling(w - 1, min_periods=w - 1).sum() if w > 1 else neg.shift(1)

    exh_long = neg & (prev_neg_run >= w - 1)  # 前 w-1 根负, 当根负 -> 跌势末端持续
    exh_long_first = pos & (neg.shift(1).rolling(w - 1, min_periods=w - 1).sum() >= w - 1) if w > 1 else (pos & neg.shift(1))
    # 标准定义: 前w根同向 + 当根反向
    exh_long_first = pos & (neg.rolling(w, min_periods=w).sum().shift(1) >= w)
    exh_short_first = neg & (pos.rolling(w, min_periods=w).sum().shift(1) >= w)
    return exh_long_first.fillna(False), exh_short_first.fillna(False)


def calibrate_thresholds(df: pd.DataFrame, cfg: KineticConfig, q_price: float = 0.25, q_dif: float = 0.20) -> KineticConfig:
    """样本内标定: price_dev 25分位 / dif_norm 20分位."""
    macd = macd_df(df, cfg)
    ema52 = ema(df["close"], cfg.ema_period)
    price_dev = (df["close"] - ema52).abs() / ema52.replace(0, np.nan)
    dif_norm = macd["dif"].abs()
    cfg.calibrated_price_dev = float(np.nanquantile(price_dev, q_price))
    cfg.calibrated_dif_norm = float(np.nanquantile(dif_norm, q_dif))
    # 不超过spec上限
    cfg.calibrated_price_dev = min(cfg.calibrated_price_dev, cfg.price_dev_threshold)
    cfg.calibrated_dif_norm = max(cfg.calibrated_dif_norm, cfg.dif_zero_min_pct)
    return cfg


def compute_all(df: pd.DataFrame, cfg: KineticConfig) -> pd.DataFrame:
    out = df.copy()
    m = macd_df(df, cfg)
    out["dif"] = m["dif"]
    out["dea"] = m["dea"]
    out["hist"] = m["hist"]
    out["ema52"] = ema(df["close"], cfg.ema_period)
    out["atr"] = atr(df, cfg.atr_period)
    out["adx"] = adx(df, cfg.adx_period)
    ema52 = out["ema52"]
    out["price_dev"] = (df["close"] - ema52).abs() / ema52.replace(0, np.nan)
    out["dif_norm"] = m["dif"].abs()
    out["vol_confirm"] = df["volume"] > df["volume"].rolling(20, min_periods=5).mean()
    exh_long, exh_short = exhaustion_flags(df, m, cfg)
    out["exh_long"] = exh_long
    out["exh_short"] = exh_short
    out["zero_axis"] = zero_axis_pattern(df, m, cfg)
    return out
