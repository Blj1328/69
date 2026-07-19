"""Config loader: yaml → KineticConfig/RiskConfig/SignalConfig/BacktestConfig."""
import yaml
from typing import Dict, Any, Tuple

from .indicators import KineticConfig
from .risk import RiskConfig
from .signals import SignalConfig
from .backtest import BacktestConfig


def build_components(yaml_path: str) -> Dict[str, Any]:
    """从yaml加载所有配置组件. 接入spec参数到KineticConfig/RiskConfig."""
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)

    k = raw.get('kinetic', {}) or {}
    intervals = k.get('tf_concordance_intervals', ['1d'])
    if isinstance(intervals, list):
        intervals = tuple(intervals)
    kinetic_cfg = KineticConfig(
        ema_period=k.get('ema_period', 52),
        price_dev_threshold=k.get('price_dev_threshold', 0.025),
        dif_zero_min_pct=k.get('dif_zero_min_pct', 0.0015),
        dif_zero_atr_mult=k.get('dif_zero_atr_mult', 0.5),
        macd_turn_window=k.get('macd_turn_window', 3),
        tf_concordance_need=k.get('tf_concordance_need', True),
        tf_concordance_intervals=intervals,
        exh_window=k.get('exh_window', 8),
        macd_fast=k.get('macd_fast', 12),
        macd_slow=k.get('macd_slow', 26),
        macd_signal=k.get('macd_signal', 9),
        atr_period=k.get('atr_period', 14),
        adx_period=k.get('adx_period', 14),
        vol_ma_period=k.get('vol_ma_period', 20),
    )

    r = raw.get('risk', {}) or {}
    risk_cfg = RiskConfig(
        stop_atr_mult=r.get('stop_atr_mult', 1.5),
        tp_atr_mult=r.get('tp_atr_mult', 3.0),
        fee_rate=r.get('fee_rate', 0.00075),
        slippage=r.get('slippage', 0.0008),
    )

    s = raw.get('signals', {}) or {}
    signal_cfg = SignalConfig(
        use_strict=s.get('use_strict', False),
        require_vol_confirm=s.get('require_vol_confirm', True),
        require_exhaustion=s.get('require_exhaustion', True),
        require_concordance=s.get('require_concordance', True),
    )

    b = raw.get('backtest', {}) or {}
    bt_cfg = BacktestConfig(
        exit_mode=b.get('exit_mode', 'kinetic_trail'),
        initial_capital=b.get('initial_capital', 100000.0),
        position_pct=b.get('position_pct', 1.0),
        kinetic_lookback=b.get('kinetic_lookback', 20),
    )

    return {
        'kinetic': kinetic_cfg,
        'risk': risk_cfg,
        'signal': signal_cfg,
        'backtest': bt_cfg,
        'main_interval': raw.get('main_interval', '4h'),
        'tf_intervals': raw.get('tf_intervals', ['4h', '1d']),
        'symbols': raw.get('symbols', ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']),
    }
