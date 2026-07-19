"""kmt.config — 从 yaml 构建组件 (spec-compliant)."""
from __future__ import annotations

from dataclasses import replace
from typing import Tuple

import yaml

from .backtest import BacktestConfig
from .indicators import KineticConfig
from .risk import RiskConfig
from .signals import SignalConfig


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_components(cfg: dict) -> Tuple[KineticConfig, RiskConfig, BacktestConfig, SignalConfig]:
    """从 dict 构建四个配置对象, 接入 spec 参数."""
    kc = cfg.get("kinetic", {}) or {}
    rc = cfg.get("risk", {}) or {}
    bc = cfg.get("backtest", {}) or {}
    sc = cfg.get("signal", {}) or {}

    kcfg = KineticConfig(
        ema_fast=int(kc.get("ema_fast", 12)),
        ema_slow=int(kc.get("ema_slow", 26)),
        ema_signal=int(kc.get("ema_signal", 9)),
        ema_period=int(kc.get("ema_period", 52)),
        price_dev_threshold=float(kc.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(kc.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(kc.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(kc.get("macd_turn_window", 3)),
        tf_concordance_need=bool(kc.get("tf_concordance_need", True)),
        tf_concordance_intervals=tuple(kc.get("tf_concordance_intervals", ("1d",))),
        exh_window=int(kc.get("exh_window", 8)),
        atr_period=int(kc.get("atr_period", 14)),
        adx_period=int(kc.get("adx_period", 14)),
        vol_ma_period=int(kc.get("vol_ma_period", 20)),
        vol_ratio_threshold=float(kc.get("vol_ratio_threshold", 1.2)),
    )

    rcfg = RiskConfig(
        stop_atr_mult=float(rc.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(rc.get("tp_atr_mult", 3.0)),
        fee_rate=float(rc.get("fee_rate", 0.00075)),
        slippage=float(rc.get("slippage", 0.0008)),
    )

    bcfg = BacktestConfig(
        exit_mode=str(bc.get("exit_mode", "kinetic_trail")),
        allow_short=bool(bc.get("allow_short", True)),
        kinetic_floor_atr_mult=float(bc.get("kinetic_floor_atr_mult", 1.5)),
        kinetic_trail_step=float(bc.get("kinetic_trail_step", 0.5)),
        max_hold_bars=int(bc.get("max_hold_bars", 200)),
        position_size=float(bc.get("position_size", 1.0)),
    )

    scfg = SignalConfig(
        strict_exh=bool(sc.get("strict_exh", True)),
        strict_vol=bool(sc.get("strict_vol", True)),
        min_atr_pct=float(sc.get("min_atr_pct", 0.0)),
        adx_trend=float(sc.get("adx_trend", 20.0)),
    )
    return kcfg, rcfg, bcfg, scfg


def from_file(path: str) -> Tuple[KineticConfig, RiskConfig, BacktestConfig, SignalConfig, dict]:
    cfg = load_yaml(path)
    return (*build_components(cfg), cfg)
