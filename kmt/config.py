"""Build runtime components from a YAML config dict."""
from dataclasses import asdict
from typing import Any, Dict

from .indicators import KineticConfig
from .risk import RiskConfig
from .signals import SignalConfig
from .backtest import BacktestConfig


def _get(d: Dict[str, Any], key: str, default):
    return d[key] if key in d else default


def build_kinetic_config(cfg: Dict[str, Any]) -> KineticConfig:
    za = cfg.get("zero_axis", {}) or {}
    return KineticConfig(
        ema_period=int(za.get("ema_period", 52)),
        price_dev_threshold=float(za.get("price_dev_threshold", 0.025)),
        dif_zero_min_pct=float(za.get("dif_zero_min_pct", 0.0015)),
        dif_zero_atr_mult=float(za.get("dif_zero_atr_mult", 0.5)),
        macd_turn_window=int(za.get("macd_turn_window", 3)),
        tf_concordance_need=bool(za.get("tf_concordance_need", True)),
        tf_concordance_intervals=tuple(za.get("tf_concordance_intervals", ["1d"])),
        exh_window=int(za.get("exh_window", 8)),
        macd_fast=int(za.get("macd_fast", 12)),
        macd_slow=int(za.get("macd_slow", 26)),
        macd_signal=int(za.get("macd_signal", 9)),
        atr_period=int(za.get("atr_period", 14)),
        adx_period=int(za.get("adx_period", 14)),
        vol_ma_period=int(za.get("vol_ma_period", 20)),
    )


def build_risk_config(cfg: Dict[str, Any]) -> RiskConfig:
    r = cfg.get("risk", {}) or {}
    return RiskConfig(
        stop_atr_mult=float(r.get("stop_atr_mult", 1.5)),
        tp_atr_mult=float(r.get("tp_atr_mult", 3.0)),
        fee_rate=float(r.get("fee_rate", 0.00075)),
        slippage=float(r.get("slippage", 0.0008)),
    )


def build_signal_config(cfg: Dict[str, Any]) -> SignalConfig:
    s = cfg.get("signals", {}) or {}
    return SignalConfig(
        use_lenient=bool(s.get("use_lenient", True)),
        require_vol_strict=bool(s.get("require_vol_strict", True)),
        require_exh_strict=bool(s.get("require_exh_strict", True)),
        tf_recent_zero_window=int(s.get("tf_recent_zero_window", 5)),
    )


def build_backtest_config(cfg: Dict[str, Any]) -> BacktestConfig:
    b = cfg.get("backtest", {}) or {}
    return BacktestConfig(
        initial_capital=float(b.get("initial_capital", 100000.0)),
        position_pct=float(b.get("position_pct", 0.95)),
        exit_mode=str(b.get("exit_mode", "kinetic_trail")),
        fee_rate=float(b.get("fee_rate", 0.00075)),
        slippage=float(b.get("slippage", 0.0008)),
        allow_short=bool(b.get("allow_short", True)),
        allow_long=bool(b.get("allow_long", True)),
    )


def build_components(cfg: Dict[str, Any]):
    """Returns (kinetic_cfg, risk_cfg, signal_cfg, bt_cfg)."""
    return (
        build_kinetic_config(cfg),
        build_risk_config(cfg),
        build_signal_config(cfg),
        build_backtest_config(cfg),
    )
