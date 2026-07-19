"""Config builder: loads yaml, merges with spec defaults, returns Config objects."""
import os
import yaml
from .indicators import KineticConfig
from .risk import RiskConfig


DEFAULT_CONFIG = {
    "main_interval": "4h",
    "tf_intervals": ["4h", "1d"],
    "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    "zero_axis": {
        "ema_period": 52,
        "price_dev_threshold": 0.025,
        "dif_zero_min_pct": 0.0015,
        "dif_zero_atr_mult": 0.5,
        "macd_turn_window": 3,
        "tf_concordance_need": True,
        "tf_concordance_intervals": ["1d"],
        "exh_window": 8,
    },
    "risk": {
        "stop_atr_mult": 1.5,
        "tp_atr_mult": 3.0,
        "fee_rate": 0.00075,
        "slippage": 0.0008,
    },
    "backtest": {
        "fee": 0.00075,
        "slip": 0.0008,
        "exit_mode": "kinetic_trail",
        "signal_col": "signal_lenient",
        "initial_capital": 100000.0,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def build_components(config_path: str = None):
    """Build (kinetic_cfg, risk_cfg, full_cfg_dict).

    If config_path is None or doesn't exist, use DEFAULT_CONFIG.
    """
    cfg_dict = dict(DEFAULT_CONFIG)
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg_dict = _deep_merge(cfg_dict, user_cfg)

    za = cfg_dict["zero_axis"]
    kinetic_cfg = KineticConfig(
        ema_period=za["ema_period"],
        price_dev_threshold=za["price_dev_threshold"],
        dif_zero_min_pct=za["dif_zero_min_pct"],
        dif_zero_atr_mult=za["dif_zero_atr_mult"],
        macd_turn_window=za["macd_turn_window"],
        tf_concordance_need=za["tf_concordance_need"],
        tf_concordance_intervals=tuple(za["tf_concordance_intervals"]),
        exh_window=za["exh_window"],
    )

    r = cfg_dict["risk"]
    risk_cfg = RiskConfig(
        stop_atr_mult=r["stop_atr_mult"],
        tp_atr_mult=r["tp_atr_mult"],
        fee_rate=r["fee_rate"],
        slippage=r["slippage"],
    )

    return kinetic_cfg, risk_cfg, cfg_dict
