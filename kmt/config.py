"""kmt.config - 配置加载与组件构建 (spec-compliant)。"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import os
import yaml

from .indicators import KineticConfig
from .risk import RiskConfig
from .signals import SignalConfig
from .backtest import BacktestConfig


def load_yaml(path: str = "/workspace/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_components(cfg: dict) -> Tuple[KineticConfig, RiskConfig, BacktestConfig, SignalConfig, dict]:
    """从配置 dict 构建 4 个组件 + 顶层 meta。"""
    meta = cfg.get("meta", {})

    za = cfg.get("zero_axis", {})
    kcfg = KineticConfig(
        ema_period=za.get("ema_period", 52),
        macd_fast=za.get("macd_fast", 12),
        macd_slow=za.get("macd_slow", 26),
        macd_signal=za.get("macd_signal", 9),
        price_dev_threshold=za.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=za.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=za.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=za.get("macd_turn_window", 3),
        tf_concordance_need=za.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(za.get("tf_concordance_intervals", ["1d"])),
        exh_window=za.get("exh_window", 8),
        atr_period=za.get("atr_period", 14),
        adx_period=za.get("adx_period", 14),
        vol_ma_period=za.get("vol_ma_period", 20),
    )

    rk = cfg.get("risk", {})
    rcfg = RiskConfig(
        stop_atr_mult=rk.get("stop_atr_mult", 1.5),
        tp_atr_mult=rk.get("tp_atr_mult", 3.0),
        fee_rate=rk.get("fee_rate", 0.00075),
        slippage=rk.get("slippage", 0.0008),
    )

    bt = cfg.get("backtest", {})
    bcfg = BacktestConfig(
        exit_mode=bt.get("exit_mode", "kinetic_trail"),
        notional=bt.get("notional", 10000.0),
        trail_window=bt.get("trail_window", 20),
        trail_atr_mult=bt.get("trail_atr_mult", 1.5),
        trend_stop_mult=bt.get("trend_stop_mult", 2.0),
        range_stop_mult=bt.get("range_stop_mult", 1.0),
        long_stop_mult=bt.get("long_stop_mult", 1.5),
        short_stop_mult=bt.get("short_stop_mult", 1.0),
    )

    sg = cfg.get("signals", {})
    scfg = SignalConfig(
        trend_adx_threshold=sg.get("trend_adx_threshold", 25.0),
        quality_use_adx=sg.get("quality_use_adx", True),
        quality_use_vol=sg.get("quality_use_vol", True),
    )

    return kcfg, rcfg, bcfg, scfg, meta


if __name__ == "__main__":
    cfg = load_yaml()
    kcfg, rcfg, bcfg, scfg, meta = build_components(cfg)
    print("KineticConfig:", kcfg)
    print("RiskConfig:", rcfg)
    print("BacktestConfig:", bcfg)
    print("SignalConfig:", scfg)
    print("Meta:", meta)
