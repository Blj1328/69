"""Build KineticConfig / RiskConfig from config.yaml."""
from __future__ import annotations

from typing import Any, Dict, Tuple

from .indicators import KineticConfig
from .risk import RiskConfig


def build_components(cfg: Dict[str, Any]) -> Tuple[KineticConfig, RiskConfig]:
    kcfg_dict = dict(cfg.get("kinetic", {}))
    rcfg_dict = dict(cfg.get("risk", {}))
    kcfg = KineticConfig(
        macd_fast=kcfg_dict.get("macd_fast", 12),
        macd_slow=kcfg_dict.get("macd_slow", 26),
        macd_signal=kcfg_dict.get("macd_signal", 9),
        ema_period=kcfg_dict.get("ema_period", 52),
        price_dev_threshold=kcfg_dict.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=kcfg_dict.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=kcfg_dict.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=kcfg_dict.get("macd_turn_window", 3),
        tf_concordance_need=kcfg_dict.get("tf_concordance_need", 1),
        tf_concordance_intervals=tuple(kcfg_dict.get("tf_concordance_intervals", ("1d",))),
        exh_window=kcfg_dict.get("exh_window", 8),
        atr_period=kcfg_dict.get("atr_period", 14),
        adx_period=kcfg_dict.get("adx_period", 14),
        vol_ma_period=kcfg_dict.get("vol_ma_period", 20),
    )
    rcfg = RiskConfig(
        stop_atr_mult=rcfg_dict.get("stop_atr_mult", 1.5),
        tp_atr_mult=rcfg_dict.get("tp_atr_mult", 3.0),
        fee_rate=rcfg_dict.get("fee_rate", 0.00075),
        slippage=rcfg_dict.get("slippage", 0.0008),
    )
    return kcfg, rcfg


def load_config(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)
