"""Signal generation for K-line Kinetic Theory.

条件链:
    strict  = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
    lenient = 归零轴 ∧ 共振

_concordance_aligned: 用 close_time 的 np.searchsorted 对齐大级别K线到主bar
    主bar开盘时刻 = 该bar的open_time (假设 close_time 为该bar收盘时刻)
    只用主bar开盘前已收盘的大级别K线方向, 防前视。
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import Components, KineticConfig, SignalConfig
from .indicators import compute_all


def _concordance_aligned(
    main_df: pd.DataFrame,
    tf_data: Dict[str, pd.DataFrame],
    cfg: KineticConfig,
) -> Dict[str, pd.DataFrame]:
    """对每个大级别, 把"主bar开盘前最近收盘的大级别K线方向"对齐到主df.index。

    返回 {interval: DataFrame indexed 同 main_df, 含 bull/bear 列}。
    主bar开盘前已收盘 = 该大级别K线的 close_time <= 主bar的 open_time。
    """
    out = {}
    # 主bar的 close_time 已作为索引(data.py 中 set_index('close_time'))
    # 要求大级别 close_time < 主bar close_time(只用主bar收盘前已收盘的大级别K线, 防前视)
    main_close_times = pd.to_datetime(main_df.index)
    try:
        main_close_ts = main_close_times.astype("int64").values
    except Exception:
        main_close_ts = np.array([pd.Timestamp(t).value for t in main_close_times])

    for iv, tdf in tf_data.items():
        if tdf is None or len(tdf) == 0:
            out[iv] = pd.DataFrame(
                {"bull": [False] * len(main_df), "bear": [False] * len(main_df)},
                index=main_df.index,
            )
            continue
        # tdf 索引即 close_time
        tf = tdf.copy()
        tf_close = pd.to_datetime(tf.index)
        try:
            tf_ts = tf_close.astype("int64").values
        except Exception:
            tf_ts = np.array([pd.Timestamp(t).value for t in tf_close])

        # 大级别方向: close > ema(长周期平滑) 简化为 close > open 且 close > prev_close
        # 这里用更稳健的: 大级别 ema(ema_period) 方向
        from .indicators import ema as _ema

        tf_ema = _ema(tf["close"], cfg.ema_period)
        tf["bull"] = (tf["close"] > tf_ema).astype(bool)
        tf["bear"] = (tf["close"] < tf_ema).astype(bool)

        # 对每个主bar, 找到 close_time < 主bar close_time 的最大索引(严格小于防前视)
        # searchsorted(tf_ts, main_close_ts, side='right') - 1
        idx = np.searchsorted(tf_ts, main_close_ts, side="right") - 1
        idx = np.clip(idx, 0, len(tf) - 1)
        # 若主bar close_time 早于第一个大级别K线, 视为无方向
        valid = idx >= 0
        bull = np.where(valid, tf["bull"].values[idx], False)
        bear = np.where(valid, tf["bear"].values[idx], False)

        out[iv] = pd.DataFrame(
            {"bull": bull, "bear": bear}, index=main_df.index
        )
    return out


def generate_signals(
    main_df: pd.DataFrame,
    tf_data: Optional[Dict[str, pd.DataFrame]],
    comp: Components,
    calibrate_cfg: Optional[KineticConfig] = None,
) -> pd.DataFrame:
    """生成 signal / signal_lenient / signal_regime / signal_quality 列。

    main_df: 主周期OHLCV, 含 close_time
    tf_data: {interval: DataFrame} 大级别OHLCV(含 close_time)
    comp: Components 配置
    calibrate_cfg: 样本内标定后的 KineticConfig(若None则用默认)
    """
    kcfg = calibrate_cfg if calibrate_cfg is not None else comp.kinetic

    # 大级别共振对齐
    tf_aligned = None
    if comp.signal.require_concordance and tf_data:
        tf_aligned = _concordance_aligned(main_df, tf_data, kcfg)

    df = compute_all(main_df, kcfg, tf_aligned=tf_aligned)

    za_long = df["zero_axis_long"].astype(bool)
    za_short = df["zero_axis_short"].astype(bool)
    exh_long = df["exh_long"].astype(bool)
    exh_short = df["exh_short"].astype(bool)
    vol_ok = df["vol_confirm"].astype(bool)

    # lenient: 归零轴 ∧ 共振(共振已在za_long/za_short中编码)
    sig_lenient_long = za_long
    sig_lenient_short = za_short

    # strict: 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
    sig_strict_long = za_long & exh_long & vol_ok
    sig_strict_short = za_short & exh_short & vol_ok

    sc = comp.signal
    if sc.mode == "strict":
        sig_long = sig_strict_long
        sig_short = sig_strict_short
    else:  # lenient
        sig_long = sig_lenient_long
        sig_short = sig_lenient_short

    # 信号: +1 多, -1 空, 0 无
    signal = pd.Series(0, index=df.index, dtype=int)
    signal[sig_long] = 1
    signal[sig_short] = -1
    # 同一根同时多空(理论上不会): 优先多
    signal[sig_long & sig_short] = 0

    signal_lenient = pd.Series(0, index=df.index, dtype=int)
    signal_lenient[sig_lenient_long] = 1
    signal_lenient[sig_lenient_short] = -1
    signal_lenient[sig_lenient_long & sig_lenient_short] = 0

    # 市场状态(基于ADX): >25 趋势, 否则震荡
    adx_ = df["adx"].fillna(0)
    signal_regime = pd.Series("range", index=df.index)
    signal_regime[adx_ >= 25] = "trend"

    # 信号质量(0-3): 多条件强度
    quality = pd.Series(0, index=df.index, dtype=int)
    quality = quality + za_long.astype(int) + za_short.astype(int)
    quality = quality + exh_long.astype(int) + exh_short.astype(int)
    quality = quality + vol_ok.astype(int)
    df["signal"] = signal
    df["signal_lenient"] = signal_lenient
    df["signal_regime"] = signal_regime
    df["signal_quality"] = quality
    return df
