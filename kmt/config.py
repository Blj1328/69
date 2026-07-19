"""Config builder: loads YAML and produces spec-compliant KineticConfig/RiskConfig."""
import yaml

from .indicators import KineticConfig
from .risk import RiskConfig


def build_components(cfg_path: str) -> dict:
    with open(cfg_path) as f:
        raw = yaml.safe_load(f)

    z = raw.get("zero_axis", {})
    kc = KineticConfig(
        ema_period=z.get("ema_period", 52),
        price_dev_threshold=z.get("price_dev_threshold", 0.025),
        dif_zero_min_pct=z.get("dif_zero_min_pct", 0.0015),
        dif_zero_atr_mult=z.get("dif_zero_atr_mult", 0.5),
        macd_turn_window=z.get("macd_turn_window", 3),
        tf_concordance_need=z.get("tf_concordance_need", True),
        tf_concordance_intervals=tuple(z.get("tf_concordance_intervals", ["1d"])),
        exh_window=z.get("exh_window", 8),
    )

    r = raw.get("risk", {})
    rc = RiskConfig(
        stop_atr_mult=r.get("stop_atr_mult", 1.5),
        tp_atr_mult=r.get("tp_atr_mult", 3.0),
        fee_rate=r.get("fee_rate", 0.00075),
        slippage=r.get("slippage", 0.0008),
    )

    bt = raw.get("backtest", {})
    return {
        "kinetic": kc,
        "risk": rc,
        "main_interval": raw.get("main_interval", "4h"),
        "tf_intervals": raw.get("tf_intervals", ["4h", "1d"]),
        "symbols": raw.get("symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT"]),
        "exit_mode": bt.get("exit_mode", "kinetic_trail"),
        "signal_mode": bt.get("signal_mode", "lenient"),
    }
