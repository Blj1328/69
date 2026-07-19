"""
kmt/config.py
统一从 yaml 配置构建 KineticConfig / RiskConfig / BacktestConfig.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .indicators import KineticConfig
from .risk import RiskConfig
from .backtest import BacktestConfig


def build_components(cfg_path: str | Path) -> dict[str, Any]:
    with open(cfg_path) as f:
        raw = yaml.safe_load(f)

    k = raw.get("zero_axis", {}) or {}
    kinetic = KineticConfig(
        ema_period=k.get("ema_period", 52),
        macd_fast=k.get("macd_fast", 12),
        macd_slow=k.get("macd_slow", 26),
        macd_signal=k.get("macd_signal", 9),
        price_dev_threshold=k.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=k.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=k.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=k.get("macd_turn_window", 3),
        tf_concordance_need=k.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(k.get("tf_concordance_intervals", ["1d"])),
        exh_window=k.get("exh_window", 8),
        adx_period=k.get("adx_period", 14),
        atr_period=k.get("atr_period", 14),
        vol_ma_period=k.get("vol_ma_period", 20),
    )

    r = raw.get("risk", {}) or {}
    risk = RiskConfig(
        stop_atr_mult=r.get("stop_atr_mult", 1.5),
        tp_atr_mult=r.get("tp_atr_mult", 3.0),
        fee_rate=r.get("fee_rate", 0.00075),
        slippage=r.get("slippage", 0.0008),
    )

    b = raw.get("backtest", {}) or {}
    bt = BacktestConfig(
        exit_mode=b.get("exit_mode", "kinetic_trail"),
        initial_capital=b.get("initial_capital", 100_000.0),
        position_size_pct=b.get("position_size_pct", 0.95),
        allow_short=b.get("allow_short", True),
        max_hold_bars=b.get("max_hold_bars", 200),
    )

    return {
        "kinetic": kinetic,
        "risk": risk,
        "backtest": bt,
        "main_interval": raw.get("main_interval", "4h"),
        "tf_intervals": raw.get("tf_intervals", ["4h", "1d"]),
        "symbols": raw.get("symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT"]),
        "raw": raw,
    }
