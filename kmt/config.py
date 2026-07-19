"""Configuration loader for KMT system.

Bridges YAML config file to spec-compliant KineticConfig / RiskConfig dataclasses
used by indicators / risk / signals / backtest modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple, Optional
import os


# ----------------------------- Kinetic indicators config -------------------

@dataclass
class KineticConfig:
    # EMA / DIF / DEA / HIST (MACD)
    ema_period: int = 52
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Zero-axis pattern thresholds (spec-compliant)
    price_dev_threshold: float = 0.025        # price within 2.5% of EMA52
    dif_zero_min_pct: float = 0.0015          # baseline 0.15% of price
    dif_zero_atr_mult: float = 0.5            # 0.5 * ATR
    macd_turn_window: int = 3                 # HIST sign flip within last 3 bars

    # Multi-timeframe concordance
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)

    # Exhaustion window (0-bar exhaustion pattern)
    exh_window: int = 8

    # Volume confirmation
    vol_confirm_mult: float = 1.1             # volume > 1.1 * rolling mean
    vol_confirm_window: int = 20

    # ADX trend strength filter
    adx_period: int = 14
    adx_threshold: float = 18.0

    # ATR
    atr_period: int = 14

    # Calibration overrides (set by calibrate_thresholds on in-sample data)
    calib_price_dev: Optional[float] = None
    calib_dif_norm: Optional[float] = None


# ----------------------------- Risk config ----------------------------------

@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075          # taker fee per side
    slippage: float = 0.0008           # slippage per side


# ----------------------------- Loader ---------------------------------------

def _coerce_intervals(val) -> Tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, (list, tuple)):
        return tuple(str(v) for v in val)
    return tuple(str(v) for v in str(val).split(","))


def build_components(yaml_cfg: dict) -> Tuple[KineticConfig, RiskConfig]:
    """Translate raw YAML dict into spec-compliant KineticConfig + RiskConfig."""
    kin_raw = dict(yaml_cfg.get("kinetic", {}) or {})
    risk_raw = dict(yaml_cfg.get("risk", {}) or {})

    # ---- KineticConfig ----
    zero = kin_raw.get("zero_axis", {}) or {}
    kc = KineticConfig(
        ema_period=int(kin_raw.get("ema_period", 52)),
        macd_fast=int(kin_raw.get("macd_fast", 12)),
        macd_slow=int(kin_raw.get("macd_slow", 26)),
        macd_signal=int(kin_raw.get("macd_signal", 9)),
        price_dev_threshold=float(zero.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(zero.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(zero.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(zero.get("macd_turn_window", 3)),
        tf_concordance_need=bool(zero.get("tf_concordance_need", True)),
        tf_concordance_intervals=_coerce_intervals(zero.get("tf_concordance_intervals", ("1d",))),
        exh_window=int(zero.get("exh_window", 8)),
        vol_confirm_mult=float(kin_raw.get("vol_confirm_mult", 1.1)),
        vol_confirm_window=int(kin_raw.get("vol_confirm_window", 20)),
        adx_period=int(kin_raw.get("adx_period", 14)),
        adx_threshold=float(kin_raw.get("adx_threshold", 18.0)),
        atr_period=int(kin_raw.get("atr_period", 14)),
    )

    # ---- RiskConfig ----
    rc = RiskConfig(
        stop_atr_mult=float(risk_raw.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(risk_raw.get("tp_atr_mult", 3.0)),
        fee_rate=float(risk_raw.get("fee_rate", 0.00075)),
        slippage=float(risk_raw.get("slippage", 0.0008)),
    )
    return kc, rc


def load_yaml(path: str) -> Tuple[KineticConfig, RiskConfig, dict]:
    import yaml
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    return build_components(cfg), cfg


if __name__ == "__main__":
    import yaml
    sample = """
    main_interval: 4h
    tf_intervals: [4h, 1d]
    kinetic:
      ema_period: 52
      zero_axis:
        price_dev_threshold: 0.025
        dif_zero_min_pct: 0.0015
        dif_zero_atr_mult: 0.5
        macd_turn_window: 3
        tf_concordance_need: true
        tf_concordance_intervals: ["1d"]
        exh_window: 8
    risk:
      stop_atr_mult: 1.5
      tp_atr_mult: 3.0
      fee_rate: 0.00075
      slippage: 0.0008
    """
    cfg = yaml.safe_load(sample)
    kc, rc = build_components(cfg)
    print("KineticConfig:", kc)
    print("RiskConfig:", rc)
