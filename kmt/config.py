"""Configuration builder - wires spec params into KineticConfig/RiskConfig."""
from dataclasses import dataclass, field
from typing import Sequence, Tuple


@dataclass
class KineticConfig:
    # EMA / MACD base
    ema_period: int = 52
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # Zero-axis pattern thresholds (spec)
    price_dev_threshold: float = 0.025   # price within 2.5% of EMA52
    dif_zero_min_pct: float = 0.0015     # 0.15% of price as DIF-zero floor
    dif_zero_atr_mult: float = 0.5       # 0.5 * ATR as DIF-zero floor
    macd_turn_window: int = 3            # HIST sign flip within last 3 bars
    # Multi-timeframe concordance
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    # Exhaustion detection (0号K线)
    exh_window: int = 8
    # Volume confirmation
    vol_confirm_window: int = 20
    vol_confirm_ratio: float = 1.2
    # ATR / ADX
    atr_period: int = 14
    adx_period: int = 14
    # Calibration overrides (populated by calibrate_thresholds)
    calib_price_dev: float = None
    calib_dif_norm: float = None


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"   # atr_spec | kinetic_trail | kinetic_atr | adaptive | asymmetry
    capital: float = 1.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


def build_components(cfg_dict: dict):
    """Build KineticConfig / RiskConfig / BacktestConfig from a raw dict."""
    kc_raw = dict(cfg_dict.get("kinetic", {}))
    rc_raw = dict(cfg_dict.get("risk", {}))
    bc_raw = dict(cfg_dict.get("backtest", {}))

    # Spec params with defaults
    kc = KineticConfig(
        ema_period=kc_raw.get("ema_period", 52),
        macd_fast=kc_raw.get("macd_fast", 12),
        macd_slow=kc_raw.get("macd_slow", 26),
        macd_signal=kc_raw.get("macd_signal", 9),
        price_dev_threshold=kc_raw.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=kc_raw.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=kc_raw.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=kc_raw.get("macd_turn_window", 3),
        tf_concordance_need=kc_raw.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(kc_raw.get("tf_concordance_intervals", ("1d",))),
        exh_window=kc_raw.get("exh_window", 8),
        vol_confirm_window=kc_raw.get("vol_confirm_window", 20),
        vol_confirm_ratio=kc_raw.get("vol_confirm_ratio", 1.2),
        atr_period=kc_raw.get("atr_period", 14),
        adx_period=kc_raw.get("adx_period", 14),
    )
    rc = RiskConfig(
        stop_atr_mult=rc_raw.get("stop_atr_mult", 1.5),
        tp_atr_mult=rc_raw.get("tp_atr_mult", 3.0),
        fee_rate=rc_raw.get("fee_rate", 0.00075),
        slippage=rc_raw.get("slippage", 0.0008),
    )
    bc = BacktestConfig(
        exit_mode=bc_raw.get("exit_mode", "kinetic_trail"),
        capital=bc_raw.get("capital", 1.0),
        fee_rate=bc_raw.get("fee_rate", 0.00075),
        slippage=bc_raw.get("slippage", 0.0008),
    )
    return kc, rc, bc
