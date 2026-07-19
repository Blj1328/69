"""Config loading: wire spec params into KineticConfig / RiskConfig."""
from __future__ import annotations
import yaml
from dataclasses import replace
from typing import Tuple

from .indicators import KineticConfig
from .risk import RiskConfig


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_components(cfg: dict) -> Tuple[KineticConfig, RiskConfig, dict]:
    """Build KineticConfig + RiskConfig from a parsed config dict."""
    za = cfg.get("zero_axis", {}) or {}
    kcfg = KineticConfig(
        ema_period=int(za.get("ema_period", 52)),
        price_dev_threshold=float(za.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(za.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(za.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(za.get("macd_turn_window", 3)),
        tf_concordance_need=bool(za.get("tf_concordance_need", True)),
        tf_concordance_intervals=tuple(za.get("tf_concordance_intervals", ["1d"])),
        exh_window=int(za.get("exh_window", 8)),
        entry_vol_mult=float(za.get("entry_vol_mult", 0.0)),
        entry_vol_window=int(za.get("entry_vol_window", 5)),
    )
    rk = cfg.get("risk", {}) or {}
    rcfg = RiskConfig(
        stop_atr_mult=float(rk.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(rk.get("tp_atr_mult", 3.0)),
        fee_rate=float(rk.get("fee_rate", 0.00075)),
        slippage=float(rk.get("slippage", 0.0008)),
    )
    return kcfg, rcfg, cfg
