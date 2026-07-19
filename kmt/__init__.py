"""K-line Kinetic Theory (KMT) quantitative trading package.

Implements Song Jianyi's kinetic energy theory:
- Zero-axis pattern (4 conditions: price near EMA52 + DIF near zero + MACD turn + multi-TF concordance)
- 0-bar exhaustion (local reversal at kinetic exhaustion point)
- Kinetic baseline trailing stop
"""

from .indicators import KineticConfig, compute_all, calibrate_thresholds, zero_axis_pattern
from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost
from .config import load_config, build_components
from .data import DataFetcher
from .signals import generate_signals
from .backtest import backtest

__all__ = [
    "KineticConfig",
    "RiskConfig",
    "compute_all",
    "calibrate_thresholds",
    "zero_axis_pattern",
    "compute_stop",
    "compute_take_profit",
    "apply_cost",
    "load_config",
    "build_components",
    "DataFetcher",
    "generate_signals",
    "backtest",
]
