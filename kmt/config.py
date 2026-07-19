"""kmt.config: build KineticConfig/RiskConfig from yaml."""
import yaml
from .indicators import KineticConfig
from .risk import RiskConfig


def load_config(path: str = '/workspace/config.yaml') -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_components(cfg_dict: dict):
    """Build (KineticConfig, RiskConfig) from config dict."""
    za = cfg_dict.get('zero_axis', {}) or {}
    intervals = za.get('tf_concordance_intervals', ['1d'])
    if isinstance(intervals, str):
        intervals = [intervals]
    kinetic = KineticConfig(
        ema_period=za.get('ema_period', 52),
        price_dev_threshold=za.get('price_dev_threshold', 0.025),
        dif_zero_min_pct=za.get('dif_zero_min_pct', 0.0015),
        dif_zero_atr_mult=za.get('dif_zero_atr_mult', 0.5),
        macd_turn_window=za.get('macd_turn_window', 3),
        tf_concordance_need=za.get('tf_concordance_need', 1),
        tf_concordance_intervals=tuple(intervals),
        exh_window=za.get('exh_window', 8),
        exh_dev_threshold=za.get('exh_dev_threshold', 0.05),
        kinetic_floor_lookback=za.get('kinetic_floor_lookback', 3),
        macd_fast=za.get('macd_fast', 12),
        macd_slow=za.get('macd_slow', 26),
        macd_signal=za.get('macd_signal', 9),
        atr_period=za.get('atr_period', 14),
        adx_period=za.get('adx_period', 14),
        vol_ma_period=za.get('vol_ma_period', 20),
        vol_ratio_threshold=za.get('vol_ratio_threshold', 1.2),
    )
    r = cfg_dict.get('risk', {}) or {}
    bt = cfg_dict.get('backtest', {}) or {}
    risk = RiskConfig(
        stop_atr_mult=r.get('stop_atr_mult', 1.5),
        tp_atr_mult=r.get('tp_atr_mult', 3.0),
        fee_rate=bt.get('fee', 0.00075),
        slippage=bt.get('slip', 0.0008),
    )
    return kinetic, risk


def build_from_file(path: str = '/workspace/config.yaml'):
    return build_components(load_config(path))
