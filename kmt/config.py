"""Config loader: build spec-compliant KineticConfig / RiskConfig from YAML."""
from __future__ import annotations

import yaml
from dataclasses import dataclass
from .indicators import KineticConfig
from .risk import RiskConfig


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_components(cfg_dict: dict) -> tuple[KineticConfig, RiskConfig, dict]:
    """Wire spec params from the parsed config dict into Kinetic/Risk configs."""
    za = cfg_dict.get("zero_axis", {}) or {}
    kcfg = KineticConfig(
        ema_period=za.get("ema_period", 52),
        price_dev_threshold=za.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=za.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=za.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=za.get("macd_turn_window", 3),
        tf_concordance_need=za.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(za.get("tf_concordance_intervals", ("1d",))),
        exh_window=za.get("exh_window", 8),
        macd_fast=za.get("macd_fast", 12),
        macd_slow=za.get("macd_slow", 26),
        macd_signal=za.get("macd_signal", 9),
        atr_period=za.get("atr_period", 14),
        adx_period=za.get("adx_period", 14),
        vol_ma_period=za.get("vol_ma_period", 20),
        vol_mult=za.get("vol_mult", 1.0),
    )

    r = cfg_dict.get("risk", {}) or {}
    rcfg = RiskConfig(
        stop_atr_mult=r.get("stop_atr_mult", 1.5),
        tp_atr_mult=r.get("tp_atr_mult", 3.0),
        fee_rate=r.get("fee_rate", 0.00075),
        slippage=r.get("slippage", 0.0008),
    )
    return kcfg, rcfg, cfg_dict


def load_config(path: str) -> tuple[KineticConfig, RiskConfig, dict]:
    return build_components(load_yaml(path))
