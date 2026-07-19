"""Config loader: build KineticConfig / RiskConfig / BacktestConfig from YAML."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import yaml

from .indicators import KineticConfig
from .risk import RiskConfig
from .backtest import BacktestConfig


@dataclass
class Components:
    kinetic: KineticConfig
    risk: RiskConfig
    backtest: BacktestConfig
    raw: Dict[str, Any]


def build_components(path: str) -> Components:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    k = raw.get("kinetic", {})
    r = raw.get("risk", {})
    b = raw.get("backtest", {})

    kcfg = KineticConfig(
        ema_period=k.get("ema_period", 52),
        macd_fast=k.get("macd_fast", 12),
        macd_slow=k.get("macd_slow", 26),
        macd_signal=k.get("macd_signal", 9),
        price_dev_threshold=k.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=k.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=k.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=k.get("macd_turn_window", 3),
        tf_concordance_need=k.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(k.get("tf_concordance_intervals", ("1d",))),
        exh_window=k.get("exh_window", 8),
        adx_period=k.get("adx_period", 14),
        atr_period=k.get("atr_period", 14),
        calib_price_dev=k.get("price_dev_threshold", 0.025),
        calib_dif_norm=k.get("dif_zero_min_pct", 0.0015),
    )

    rcfg = RiskConfig(
        stop_atr_mult=r.get("stop_atr_mult", 1.5),
        tp_atr_mult=r.get("tp_atr_mult", 3.0),
        fee_rate=r.get("fee_rate", 0.00075),
        slippage=r.get("slippage", 0.0008),
    )

    bcfg = BacktestConfig(
        exit_mode=b.get("exit_mode", "kinetic_trail"),
        signal_mode=b.get("signal_mode", "lenient"),
        initial_capital=b.get("initial_capital", 100_000.0),
        position_size_pct=b.get("position_size_pct", 1.0),
        max_hold_bars=b.get("max_hold_bars", 200),
    )

    return Components(kinetic=kcfg, risk=rcfg, backtest=bcfg, raw=raw)
