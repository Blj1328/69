"""配置加载与统一构建。"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .indicators import KineticConfig
from .signals import SignalConfig
from .risk import RiskConfig
from .data import DataFetcher


def load_config(path: str | Path = "config.yaml") -> dict:
    p = Path(path)
    if not p.exists():
        # 兼容包内默认配置
        p = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_components(cfg: dict):
    """从配置字典构建各组件。"""
    kcfg = KineticConfig(
        trend_confirm_bars=cfg["kinetic"]["trend_confirm_bars"],
        lookback_offset=cfg["kinetic"]["lookback_offset"],
        breakout_mode=cfg["kinetic"]["breakout_mode"],
        volume_ratio_threshold=cfg["kinetic"]["volume_ratio_threshold"],
        volume_avg_window=cfg["kinetic"]["volume_avg_window"],
        fast_period=cfg["zero_axis"]["fast_period"],
        slow_period=cfg["zero_axis"]["slow_period"],
        signal_period=cfg["zero_axis"]["signal_period"],
        zero_band=cfg["zero_axis"]["zero_band"],
        atr_period=cfg["risk"]["atr_period"],
    )
    scfg = SignalConfig(
        weights=cfg["weights"].copy(),
        entry_score_long=cfg["weights"]["entry_score_long"],
        entry_score_short=cfg["weights"]["entry_score_short"],
        min_tf_concordance=cfg["zero_axis"]["min_tf_concordance"],
        tf_intervals=tuple(cfg["symbol"]["tf_intervals"]),
        require_cross_up=cfg["zero_axis"]["require_cross_up"],
        use_trend_filter=cfg["zero_axis"].get("use_trend_filter", True),
        adx_threshold=cfg["zero_axis"].get("adx_threshold", 20.0),
    )
    rcfg = RiskConfig(
        risk_per_trade=cfg["risk"]["risk_per_trade"],
        max_positions=cfg["risk"]["max_positions"],
        leverage=cfg["risk"]["leverage"],
        stop_loss_mode=cfg["risk"]["stop_loss_mode"],
        atr_period=cfg["risk"]["atr_period"],
        atr_mult=cfg["risk"]["atr_mult"],
        fixed_pct=cfg["risk"]["fixed_pct"],
        take_profit_mode=cfg["risk"]["take_profit_mode"],
        risk_reward=cfg["risk"]["risk_reward"],
        allow_short=cfg["risk"]["allow_short"],
        fee_rate=cfg["backtest"]["fee_rate"],
        slippage=cfg["backtest"]["slippage"],
    )
    ex = cfg["exchange"]
    fetcher = DataFetcher(base_url=ex["base_url"],
                          fallback_urls=ex.get("fallback_urls"),
                          timeout=ex["timeout"])
    return kcfg, scfg, rcfg, fetcher
