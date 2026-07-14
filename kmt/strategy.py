"""策略层: 将信号引擎 + 风控 + 指标组合为可直接调用的策略接口。

归零轴形态策略 (主):
  入场: 多周期共振 + 主周期归零轴形态(回踩金叉/站上零轴) + 动能底线保护 + 量能配合
  出场: 反向信号 / 跌破动能底线 / 盈亏比止盈 / 跟踪止损
辅助: 动能警戒线突破、动能背离、量能
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .indicators import KineticConfig
from .signals import SignalEngine, SignalConfig
from .risk import RiskConfig
from .data import DataFetcher


@dataclass
class StrategyConfig:
    symbol: str = "BTCUSDT"
    main_interval: str = "1h"
    tf_intervals: tuple = ("15m", "1h", "4h", "1d")
    lookback_bars: int = 1500


class KineticZeroAxisStrategy:
    """归零轴形态策略(主) 完整封装: 取数 -> 指标 -> 信号 -> 决策。"""

    def __init__(self, kcfg: KineticConfig, scfg: SignalConfig,
                 rcfg: RiskConfig, fetcher: Optional[DataFetcher] = None):
        self.kcfg = kcfg
        self.scfg = scfg
        self.rcfg = rcfg
        self.fetcher = fetcher or DataFetcher()
        self.engine = SignalEngine(kcfg, scfg)

    def prepare(self, symbol: str, main_interval: str,
                tf_intervals: tuple, lookback_bars: int = 1500) -> tuple:
        """抓取主周期与多周期数据。"""
        end = pd.Timestamp.now(tz="UTC")
        # 按周期估算起始时间 (留足 lookback_bars)
        mins = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}
        start = end - pd.Timedelta(minutes=mins.get(main_interval, 60) * lookback_bars * 1.2)
        main_df = self.fetcher.fetch_ohlcv(symbol, main_interval, start, end)
        multi_tf = {}
        for iv in tf_intervals:
            if iv == main_interval:
                multi_tf[iv] = main_df
                continue
            iv_start = end - pd.Timedelta(minutes=mins.get(iv, 60) * lookback_bars * 1.2)
            multi_tf[iv] = self.fetcher.fetch_ohlcv(symbol, iv, iv_start, end)
        return main_df, multi_tf

    def latest_signal(self, symbol: str, main_interval: str,
                      tf_intervals: tuple = ("15m", "1h", "4h", "1d"),
                      lookback_bars: int = 1500) -> dict:
        """获取最新一根K线的信号决策。"""
        main_df, multi_tf = self.prepare(symbol, main_interval, tf_intervals, lookback_bars)
        scores = self.engine.generate(main_df, multi_tf)
        if scores.empty:
            return dict(signal=0, reason="无数据")
        last = scores.iloc[-1]
        sig = int(last.get("signal", 0))
        reason = self._explain(last)
        return dict(
            signal=sig, time=scores.index[-1], close=float(last["close"]),
            long_score=float(last["long_score"]), short_score=float(last["short_score"]),
            dif=float(last.get("dif", 0)), reason=reason,
            kinetic_bottom=float(last["kinetic_bottom_line"])
            if pd.notna(last.get("kinetic_bottom_line")) else None,
            kinetic_warning=float(last["kinetic_warning_line"])
            if pd.notna(last.get("kinetic_warning_line")) else None,
        )

    @staticmethod
    def _explain(row: pd.Series) -> str:
        parts = []
        if bool(row.get("za_long_signal", False)):
            parts.append("归零轴做多形态(回踩金叉)")
        if bool(row.get("za_short_signal", False)):
            parts.append("归零轴做空形态(反抽死叉)")
        if bool(row.get("bottom_divergence", False)):
            parts.append("底背离")
        if bool(row.get("top_divergence", False)):
            parts.append("顶背离")
        if bool(row.get("vol_surge", False)):
            parts.append("放量")
        if pd.notna(row.get("kinetic_bottom_line")) and bool(row.get("bottom_active", False)):
            parts.append("动能底线保护中")
        if "tf_long_cnt" in row.index and pd.notna(row.get("tf_long_cnt")):
            parts.append(f"多周期多头{int(row['tf_long_cnt'])}线")
        return " + ".join(parts) if parts else "无显著形态"
