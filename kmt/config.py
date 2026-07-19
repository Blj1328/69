"""Config loader: parses /workspace/config.yaml and builds KineticConfig + RiskConfig."""
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import os
import yaml

from .indicators import KineticConfig
from .risk import RiskConfig


def build_components(cfg_dict: Dict[str, Any]) -> Tuple[KineticConfig, RiskConfig, Dict[str, Any]]:
    """Build (KineticConfig, RiskConfig, backtest_cfg) from a parsed YAML dict.

    Expected YAML structure:
      main_interval: 4h
      tf_intervals: [4h, 1d]
      zero_axis:
        ema_period: 52
        price_dev_threshold: 0.025
        dif_zero_min_pct: 0.0015
        dif_zero_atr_mult: 0.5
        macd_turn_window: 3
        tf_concordance_need: true
        tf_concordance_intervals: [1d]
        exh_window: 8
        macd_fast: 12
        macd_slow: 26
        macd_signal: 9
        atr_period: 14
        adx_period: 14
        vol_ma_window: 20
      risk:
        stop_atr_mult: 1.5
        tp_atr_mult: 3.0
        fee_rate: 0.00075
        slippage: 0.0008
      backtest:
        initial_capital: 100000
        exit_mode: kinetic_trail
    """
    za = cfg_dict.get("zero_axis", {}) or {}
    rk = cfg_dict.get("risk", {}) or {}
    bt = cfg_dict.get("backtest", {}) or {}

    # Normalize tf_concordance_intervals to tuple of strings
    tci = za.get("tf_concordance_intervals", ["1d"])
    if isinstance(tci, str):
        tci = (tci,)
    else:
        tci = tuple(str(x) for x in tci)

    kinetic = KineticConfig(
        ema_period=int(za.get("ema_period", 52)),
        price_dev_threshold=float(za.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(za.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(za.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(za.get("macd_turn_window", 3)),
        tf_concordance_need=bool(za.get("tf_concordance_need", True)),
        tf_concordance_intervals=tci,
        exh_window=int(za.get("exh_window", 8)),
        macd_fast=int(za.get("macd_fast", 12)),
        macd_slow=int(za.get("macd_slow", 26)),
        macd_signal=int(za.get("macd_signal", 9)),
        atr_period=int(za.get("atr_period", 14)),
        adx_period=int(za.get("adx_period", 14)),
        vol_ma_window=int(za.get("vol_ma_window", 20)),
    )

    risk = RiskConfig(
        stop_atr_mult=float(rk.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(rk.get("tp_atr_mult", 3.0)),
        fee_rate=float(rk.get("fee_rate", 0.00075)),
        slippage=float(rk.get("slippage", 0.0008)),
    )

    backtest_cfg = {
        "initial_capital": float(bt.get("initial_capital", 100000)),
        "exit_mode": str(bt.get("exit_mode", "kinetic_trail")),
    }
    return kinetic, risk, backtest_cfg


def load_config(path: str = "/workspace/config.yaml") -> Tuple[KineticConfig, RiskConfig, Dict[str, Any]]:
    with open(path, "r") as f:
        cfg_dict = yaml.safe_load(f) or {}
    return build_components(cfg_dict)
