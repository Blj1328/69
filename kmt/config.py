"""Config loader: build KineticConfig / RiskConfig / BacktestConfig from YAML."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import yaml

from .indicators import KineticConfig
from .risk import RiskConfig
from .backtest import BacktestConfig


@dataclass
class AppConfig:
    main_interval: str
    tf_intervals: list
    symbols: list
    kinetic: KineticConfig
    risk: RiskConfig
    backtest: BacktestConfig


def build_components(cfg_dict: dict) -> AppConfig:
    """Wire spec parameters from raw config dict into KineticConfig/RiskConfig."""
    k = cfg_dict.get("zero_axis", {}) or {}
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
        tf_concordance_intervals=tuple(k.get("tf_concordance_intervals", ("1d",))),
        exh_window=k.get("exh_window", 8),
        adx_period=k.get("adx_period", 14),
        adx_threshold=k.get("adx_threshold", 20.0),
        vol_ma_period=k.get("vol_ma_period", 20),
        vol_ratio_threshold=k.get("vol_ratio_threshold", 1.0),
        atr_period=k.get("atr_period", 14),
    )

    r = cfg_dict.get("risk", {}) or {}
    risk = RiskConfig(
        stop_atr_mult=r.get("stop_atr_mult", 1.5),
        tp_atr_mult=r.get("tp_atr_mult", 3.0),
        fee_rate=r.get("fee_rate", 0.00075),
        slippage=r.get("slippage", 0.0008),
    )

    b = cfg_dict.get("backtest", {}) or {}
    bt = BacktestConfig(
        exit_mode=b.get("exit_mode", "kinetic_trail"),
        initial_capital=b.get("initial_capital", 100_000.0),
        position_size_pct=b.get("position_size_pct", 1.0),
        allow_short=b.get("allow_short", True),
        kinetic_trail_atr_mult=b.get("kinetic_trail_atr_mult", 1.0),
    )

    return AppConfig(
        main_interval=cfg_dict.get("main_interval", "4h"),
        tf_intervals=cfg_dict.get("tf_intervals", ["4h", "1d"]),
        symbols=cfg_dict.get("symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT"]),
        kinetic=kinetic,
        risk=risk,
        backtest=bt,
    )


def load_yaml(path: str) -> AppConfig:
    with open(path, "r") as f:
        cfg_dict = yaml.safe_load(f)
    return build_components(cfg_dict)
