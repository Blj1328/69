"""信号生成: strict/lenient 链 + 多级别共振对齐(防前视).

条件链:
- strict  = 归零轴 ∧ 0号K线竭尽 ∧ 量价 ∧ 共振
- lenient = 归零轴 ∧ 共振

_concordance_aligned: 用 close_time 的 np.searchsorted 对齐
防前视: 只用主bar close_time 之前已收盘的大级别K线
"""
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import pandas as pd

from .indicators import KineticConfig, zero_axis_pattern


@dataclass
class SignalConfig:
    use_strict: bool = False        # 默认lenient
    require_vol_confirm: bool = True
    require_exhaustion: bool = True
    require_concordance: bool = True


def _concordance_aligned(main_df: pd.DataFrame, tf_df: pd.DataFrame,
                         side: int = 0) -> pd.Series:
    """将大级别K线方向对齐到主周期, 严格防前视.

    用 tf_df.close_time 的 np.searchsorted 找到 ≤ main_df.close_time 的最近已收盘大级别K线,
    取其方向(open→close 涨/跌)作为共振信号.

    side: 0=任意方向共振(非0即可); 1=多头共振(大级别涨); -1=空头共振(大级别跌)
    """
    if tf_df is None or len(tf_df) == 0:
        return pd.Series(True, index=main_df.index)

    main_ct = main_df['close_time'].values
    tf_ct = tf_df['close_time'].values
    tf_close = tf_df['close'].values
    tf_open = tf_df['open'].values

    # 大级别方向: 收盘>开盘=+1, 收盘<开盘=-1, 否则0
    tf_dir = np.sign(tf_close - tf_open)

    # searchsorted(side='right') 给出插入位置, -1 即为 <= main_ct 的最后一个索引
    idx = np.searchsorted(tf_ct, main_ct, side='right') - 1
    valid = idx >= 0
    idx_clipped = np.clip(idx, 0, len(tf_ct) - 1)

    aligned_dir = np.where(valid, tf_dir[idx_clipped], 0)

    if side == 0:
        result = aligned_dir != 0
    elif side == 1:
        result = aligned_dir > 0
    else:
        result = aligned_dir < 0

    return pd.Series(result, index=main_df.index)


def generate_signals(df: pd.DataFrame, sig_cfg: SignalConfig,
                     tf_dfs: Optional[Dict[str, pd.DataFrame]] = None,
                     kinetic_cfg: KineticConfig = None) -> pd.DataFrame:
    """生成交易信号.

    输入df已含 compute_all 的所有列(含 zero_axis).
    tf_dfs: {'1d': df_daily, ...} 大级别K线
    输出列: signal / signal_lenient / signal_strict / signal_regime / signal_quality
    """
    out = df.copy()

    # 多级别共振
    if sig_cfg.require_concordance and tf_dfs:
        concord = pd.Series(True, index=df.index)
        for interval, tf_df in tf_dfs.items():
            concord = concord & _concordance_aligned(df, tf_df)
        out['concordance'] = concord.fillna(False)
    else:
        out['concordance'] = pd.Series(True, index=df.index)

    # 重算 zero_axis (含concordance)
    if kinetic_cfg is None:
        kinetic_cfg = KineticConfig()
    out['zero_axis'] = zero_axis_pattern(out, kinetic_cfg)

    # 信号方向: HIST sign 决定多空
    # 多头: HIST>0 (动能向上) ∧ 归零轴 ∧ 共振
    # 空头: HIST<0 (动能向下) ∧ 归零轴 ∧ 共振
    hist_pos = out['hist'] > 0
    hist_neg = out['hist'] < 0

    # lenient: 归零轴 ∧ 共振
    lenient_long = out['zero_axis'] & out['concordance'] & hist_pos
    lenient_short = out['zero_axis'] & out['concordance'] & hist_neg

    # strict: lenient ∧ 0号K线竭尽 ∧ 量价
    strict_long = lenient_long & out['exh_long'] & out['vol_confirm']
    strict_short = lenient_short & out['exh_short'] & out['vol_confirm']

    sig_long = strict_long if sig_cfg.use_strict else lenient_long
    sig_short = strict_short if sig_cfg.use_strict else lenient_short

    out['signal_long'] = sig_long.fillna(False)
    out['signal_short'] = sig_short.fillna(False)
    out['signal_lenient_long'] = lenient_long.fillna(False)
    out['signal_lenient_short'] = lenient_short.fillna(False)
    out['signal_strict_long'] = strict_long.fillna(False)
    out['signal_strict_short'] = strict_short.fillna(False)

    # signal_regime: +1做多 -1做空 0空仓
    regime = pd.Series(0, index=df.index, dtype=int)
    regime[sig_long.fillna(False).values] = 1
    regime[sig_short.fillna(False).values] = -1
    out['signal_regime'] = regime

    # signal: 主信号(用于backtest)
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[sig_long.fillna(False).values] = 1
    sig[sig_short.fillna(False).values] = -1
    out['signal'] = sig

    # signal_quality: 0-4 (zero_axis + concordance + exh + vol)
    exh_any = (out['exh_long'] | out['exh_short']).fillna(False).astype(int)
    quality = (
        out['zero_axis'].fillna(False).astype(int)
        + out['concordance'].fillna(False).astype(int)
        + exh_any
        + out['vol_confirm'].fillna(False).astype(int)
    )
    out['signal_quality'] = quality

    return out
