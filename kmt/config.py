"""Config loading and component building for KMT.

build_components connects spec params from config.yaml to KineticConfig / RiskConfig.
"""
from __future__ import annotations

import os
from typing import Tuple

import yaml

from .indicators import KineticConfig
from .risk import RiskConfig


def load_config(path: str = "/workspace/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_components(cfg: dict) -> Tuple[KineticConfig, RiskConfig]:
    """Build KineticConfig and RiskConfig from a parsed config dict."""
    z = cfg.get("zero_axis", {})
    kcfg = KineticConfig(
        ema_period=z.get("ema_period", 52),
        macd_fast=z.get("macd_fast", 12),
        macd_slow=z.get("macd_slow", 26),
        macd_signal=z.get("macd_signal", 9),
        price_dev_threshold=z.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=z.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=z.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=z.get("macd_turn_window", 3),
        tf_concordance_need=z.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(z.get("tf_concordance_intervals", ["1d"])),
        exh_window=z.get("exh_window", 8),
        adx_period=z.get("adx_period", 14),
        adx_threshold=z.get("adx_threshold", 20.0),
        atr_period=z.get("atr_period", 14),
        vol_ma_period=z.get("vol_ma_period", 20),
        vol_mult=z.get("vol_mult", 1.2),
    )

    r = cfg.get("risk", {})
    rcfg = RiskConfig(
        stop_atr_mult=r.get("stop_atr_mult", 1.5),
        tp_atr_mult=r.get("tp_atr_mult", 3.0),
        fee_rate=r.get("fee_rate", 0.00075),
        slippage=r.get("slippage", 0.0008),
    )

    return kcfg, rcfg
