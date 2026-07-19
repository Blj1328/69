"""KMT configuration: build components from config.yaml."""
import yaml

from .indicators import KineticConfig
from .risk import RiskConfig


def build_components(config_path):
    """Read config.yaml and build (KineticConfig, RiskConfig, bt_cfg_dict, main_cfg_dict)."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    za = raw.get("zero_axis", {}) or {}
    intervals = za.get("tf_concordance_intervals", ["1d"])
    if isinstance(intervals, str):
        intervals = [intervals]
    kinetic_cfg = KineticConfig(
        ema_period=int(za.get("ema_period", 52)),
        price_dev_threshold=float(za.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(za.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(za.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(za.get("macd_turn_window", 3)),
        tf_concordance_need=bool(za.get("tf_concordance_need", True)),
        tf_concordance_intervals=tuple(intervals),
        exh_window=int(za.get("exh_window", 8)),
    )

    risk_raw = raw.get("risk", {}) or {}
    risk_cfg = RiskConfig(
        stop_atr_mult=float(risk_raw.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(risk_raw.get("tp_atr_mult", 3.0)),
        fee_rate=float(risk_raw.get("fee_rate", 0.00075)),
        slippage=float(risk_raw.get("slippage", 0.0008)),
    )

    bt_raw = raw.get("backtest", {}) or {}
    bt_cfg = dict(
        exit_mode=str(bt_raw.get("exit_mode", "kinetic_trail")),
        initial_capital=float(bt_raw.get("initial_capital", 100000.0)),
        position_pct=float(bt_raw.get("position_pct", 1.0)),
    )

    main_cfg = dict(
        main_interval=str(raw.get("main_interval", "4h")),
        tf_intervals=list(raw.get("tf_intervals", ["4h", "1d"])),
        symbols=list(raw.get("symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT"])),
    )

    return kinetic_cfg, risk_cfg, bt_cfg, main_cfg
