"""K-line Kinetic Theory (KMT) quantitative trading system.

Spec-compliant rebuild. See /workspace/README context above and iterate_log.md
for the iteration history.
"""
from .config import build_components, load_config
from .indicators import KineticConfig, compute_all, calibrate_thresholds
from .risk import RiskConfig, compute_stop, compute_take_profit, apply_cost
from .signals import generate_signals
from .backtest import run_backtest
from .data import DataFetcher

__all__ = [
    "build_components",
    "load_config",
    "KineticConfig",
    "compute_all",
    "calibrate_thresholds",
    "RiskConfig",
    "compute_stop",
    "compute_take_profit",
    "apply_cost",
    "generate_signals",
    "run_backtest",
    "DataFetcher",
]
