"""配置加载, 接入 spec 参数到 KineticConfig/RiskConfig/BacktestConfig."""
from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any, Dict

import yaml

from .indicators import KineticConfig
from .risk import RiskConfig
from .backtest import BacktestConfig
from .signals import SignalConfig


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_components(cfg_dict: Dict[str, Any]) -> dict:
    k_cfg = cfg_dict.get("kinetic", {})
    r_cfg = cfg_dict.get("risk", {})
    b_cfg = cfg_dict.get("backtest", {})
    s_cfg = cfg_dict.get("signals", {})

    kinetic = KineticConfig(
        macd_fast=k_cfg.get("macd_fast", 12),
        macd_slow=k_cfg.get("macd_slow", 26),
        macd_signal=k_cfg.get("macd_signal", 9),
        ema_period=k_cfg.get("ema_period", 52),
        price_dev_threshold=k_cfg.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=k_cfg.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=k_cfg.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=k_cfg.get("macd_turn_window", 3),
        tf_concordance_need=k_cfg.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(k_cfg.get("tf_concordance_intervals", ("1d",))),
        exh_window=k_cfg.get("exh_window", 8),
        atr_period=k_cfg.get("atr_period", 14),
        adx_period=k_cfg.get("adx_period", 14),
    )

    risk = RiskConfig(
        stop_atr_mult=r_cfg.get("stop_atr_mult", 1.5),
        tp_atr_mult=r_cfg.get("tp_atr_mult", 3.0),
        fee_rate=r_cfg.get("fee_rate", 0.00075),
        slippage=r_cfg.get("slippage", 0.0008),
    )

    backtest = BacktestConfig(
        exit_mode=b_cfg.get("exit_mode", "kinetic_trail"),
        risk=risk,
        initial_capital=b_cfg.get("initial_capital", 100_000.0),
        position_size_pct=b_cfg.get("position_size_pct", 0.95),
    )

    signals = SignalConfig(
        strict=s_cfg.get("strict", False),
        concordance_need=s_cfg.get("concordance_need", True),
    )

    return {"kinetic": kinetic, "risk": risk, "backtest": backtest, "signals": signals}


def load_config(path: str) -> dict:
    return build_components(load_yaml(path))
