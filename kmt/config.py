"""Configuration loader: builds KineticConfig / RiskConfig from yaml."""

import yaml

from .indicators import KineticConfig
from .risk import RiskConfig


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_components(cfg_dict: dict):
    """Construct KineticConfig + RiskConfig from raw config dict."""
    z = cfg_dict.get("zero_axis", {}) or {}
    kc = KineticConfig(
        ema_period=int(z.get("ema_period", 52)),
        price_dev_threshold=float(z.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(z.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(z.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(z.get("macd_turn_window", 3)),
        tf_concordance_need=bool(z.get("tf_concordance_need", True)),
        tf_concordance_intervals=tuple(z.get("tf_concordance_intervals", ["1d"])),
        exh_window=int(z.get("exh_window", 8)),
        atr_period=int(z.get("atr_period", 14)),
        adx_period=int(z.get("adx_period", 14)),
        macd_fast=int(z.get("macd_fast", 12)),
        macd_slow=int(z.get("macd_slow", 26)),
        macd_signal=int(z.get("macd_signal", 9)),
        vol_ma_period=int(z.get("vol_ma_period", 20)),
    )

    r = cfg_dict.get("risk", {}) or {}
    rc = RiskConfig(
        stop_atr_mult=float(r.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(r.get("tp_atr_mult", 3.0)),
        fee_rate=float(r.get("fee_rate", 0.00075)),
        slippage=float(r.get("slippage", 0.0008)),
    )
    return kc, rc
