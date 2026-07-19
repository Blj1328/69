"""kmt.signals - 信号生成 (spec-compliant)。

条件链:
  strict   = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
  lenient  = 归零轴 ∧ 共振

防前视:
  - 信号 bar i 收盘挂单, bar i+1 开盘成交 (在 backtest 中实现)
  - 大级别共振用 close_time 的 np.searchsorted 对齐, 只用主bar开盘前已收盘的大级别K线
    (实现在 kmt.indicators._compute_concordance)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .indicators import KineticConfig, compute_all, calibrate_thresholds


@dataclass
class SignalConfig:
    """信号配置。"""
    # regime: ADX 阈值
    trend_adx_threshold: float = 25.0
    # quality 权重
    quality_use_adx: bool = True
    quality_use_vol: bool = True


def generate(df: pd.DataFrame, kcfg: KineticConfig,
             higher_tf_df: pd.DataFrame | None = None,
             scfg: SignalConfig | None = None) -> pd.DataFrame:
    """在已含 OHLCV 的 df 上生成信号列。

    输出列:
      signal          : strict 信号 (+1 多, -1 空, 0 无)
      signal_lenient  : lenient 信号
      signal_regime   : 1 趋势多 / -1 趋势空 / 0 震荡
      signal_quality  : 0..1 信号质量评分
    以及 compute_all 产出的所有列。
    """
    if scfg is None:
        scfg = SignalConfig()

    out = compute_all(df, kcfg, higher_tf_df=higher_tf_df)

    # lenient: 归零轴 ∧ 共振 (za_long/za_short 已含 C1+C2+C3+concord)
    long_lenient = out["za_long"].fillna(False).astype(bool)
    short_lenient = out["za_short"].fillna(False).astype(bool)

    # strict: lenient ∧ 0号K线竭尽 ∧ 量价
    # exh_long/exh_short 已含 c1 ∧ c2 ∧ turn ∧ vol_confirm, 这里再与 za_long/za_short 求交集以严格化
    strict_long = long_lenient & out["exh_long"].fillna(False).astype(bool)
    strict_short = short_lenient & out["exh_short"].fillna(False).astype(bool)

    signal = pd.Series(0, index=out.index, dtype=int)
    signal[strict_long] = 1
    signal[strict_short] = -1

    signal_lenient = pd.Series(0, index=out.index, dtype=int)
    signal_lenient[long_lenient] = 1
    signal_lenient[short_lenient] = -1

    # regime: ADX 高 + EMA52 斜率方向
    adx = out["adx"].fillna(0.0)
    ema52 = out["ema52"]
    ema_slope = ema52.diff(5).fillna(0.0)
    regime = pd.Series(0, index=out.index, dtype=int)
    regime[(adx >= scfg.trend_adx_threshold) & (ema_slope > 0)] = 1
    regime[(adx >= scfg.trend_adx_threshold) & (ema_slope < 0)] = -1
    out["signal_regime"] = regime

    # quality: 0..1, 基于 adx 标准化 + 量比
    adx_norm = (adx / 50.0).clip(0.0, 1.0)
    vol_ratio = (out["volume"] / out["vol_ma"].replace(0, np.nan)).fillna(1.0).clip(0.0, 3.0)
    vol_norm = (vol_ratio / 3.0).clip(0.0, 1.0)
    quality = 0.5 * adx_norm + 0.5 * vol_norm
    out["signal_quality"] = quality

    out["signal"] = signal
    out["signal_lenient"] = signal_lenient

    return out


def calibrate(df_sample: pd.DataFrame, kcfg: KineticConfig) -> KineticConfig:
    """在样本内 df 上标定阈值 (调用 indicators.calibrate_thresholds)。"""
    # 先用默认 cfg 计算一次, 拿到 price_dev/dif_norm 列
    computed = compute_all(df_sample, kcfg, higher_tf_df=None)
    return calibrate_thresholds(computed, kcfg)


if __name__ == "__main__":
    np.random.seed(0)
    n = 1000
    idx = pd.date_range("2024-01-01", periods=n, freq="4h")
    px = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        "open": px, "high": px + 1, "low": px - 1, "close": px,
        "volume": np.random.rand(n) * 1000,
    }, index=idx)
    df.index.name = "close_time"

    kcfg = KineticConfig()
    out = generate(df, kcfg)
    print("signal counts:", out["signal"].value_counts().to_dict())
    print("signal_lenient counts:", out["signal_lenient"].value_counts().to_dict())
    print("regime counts:", out["signal_regime"].value_counts().to_dict())
