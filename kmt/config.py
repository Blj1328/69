"""kmt.config - 从 YAML 加载并构建各模块配置。"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Tuple

import yaml

from .indicators import KineticConfig
from .risk import RiskConfig
from .backtest import BacktestConfig


def build_components(cfg_path: str) -> Tuple[KineticConfig, BacktestConfig, Dict[str, Any]]:
    """从 yaml 构建配置. 返回 (kinetic_cfg, bt_cfg, raw_dict)
    yaml 结构示例:
      main_interval: 4h
      tf_intervals: [4h, 1d]
      zero_axis:
        ema_period: 52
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
      backtest:
        exit_mode: kinetic_trail
    """
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    za = dict(raw.get("zero_axis", {}))
    intervals = za.get("tf_concordance_intervals") or ("1d",)
    if isinstance(intervals, list):
        intervals = tuple(intervals)
    kcfg = KineticConfig(
        ema_period=int(za.get("ema_period", 52)),
        price_dev_threshold=float(za.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(za.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(za.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(za.get("macd_turn_window", 3)),
        tf_concordance_need=bool(za.get("tf_concordance_need", True)),
        tf_concordance_intervals=intervals,
        exh_window=int(za.get("exh_window", 8)),
    )

    r = dict(raw.get("risk", {}))
    rcfg = RiskConfig(
        stop_atr_mult=float(r.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(r.get("tp_atr_mult", 3.0)),
        fee_rate=float(r.get("fee_rate", 0.00075)),
        slippage=float(r.get("slippage", 0.0008)),
    )

    bt = dict(raw.get("backtest", {}))
    bt_cfg = BacktestConfig(
        exit_mode=str(bt.get("exit_mode", "kinetic_trail")),
        risk=rcfg,
    )

    return kcfg, bt_cfg, raw


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
