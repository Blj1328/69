"""Configuration objects for K-line Kinetic Theory strategy.

Implements spec-compliant KineticConfig / RiskConfig with the parameters required
by the Song Jianyi kinetic theory:

KineticConfig:
    ema_period=52              -- 主EMA周期
    price_dev_threshold=0.025  -- 价格贴近EMA52的偏差阈值(2.5%)
    dif_zero_min_pct=0.0015    -- DIF归零静态阈值(0.15%×价)
    dif_zero_atr_mult=0.5      -- DIF归零ATR倍数(0.5×ATR)
    macd_turn_window=3         -- MACD转向判定窗口(HIST由负转正/由正转负最近3根)
    tf_concordance_need=True   -- 是否要求多级别共振
    tf_concordance_intervals=("1d",)  -- 共振大级别
    exh_window=8               -- 竭尽窗口(0号K线判定)

RiskConfig:
    stop_atr_mult=1.5          -- 止损ATR倍数
    tp_atr_mult=3.0            -- 止盈ATR倍数(空头用 inf 表示无止盈)
    fee_rate=0.00075           -- 单边手续费
    slippage=0.0008            -- 单边滑点
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class KineticConfig:
    # EMA / 价格贴近
    ema_period: int = 52
    price_dev_threshold: float = 0.025
    # DIF归零动态阈值
    dif_zero_min_pct: float = 0.0015
    dif_zero_atr_mult: float = 0.5
    # MACD转向
    macd_turn_window: int = 3
    # 多级别共振
    tf_concordance_need: bool = True
    tf_concordance_intervals: Tuple[str, ...] = ("1d",)
    # 0号K线竭尽判定
    exh_window: int = 8
    # MACD参数
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # ATR
    atr_period: int = 14
    # ADX
    adx_period: int = 14
    # 量能确认
    vol_ma_period: int = 20
    vol_ratio_threshold: float = 1.2


@dataclass
class RiskConfig:
    stop_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    fee_rate: float = 0.00075
    slippage: float = 0.0008


@dataclass
class SignalConfig:
    # 信号模式: strict / lenient
    mode: str = "lenient"
    # 量能确认开关(lenient下可选)
    require_vol_confirm: bool = False
    # 共振开关
    require_concordance: bool = True


@dataclass
class BacktestConfig:
    exit_mode: str = "kinetic_trail"  # atr_spec / kinetic_trail / kinetic_atr / adaptive / asymmetry
    fee_rate: float = 0.00075
    slippage: float = 0.0008
    # 起始资金
    initial_capital: float = 100000.0
    # 仓位比例(单笔)
    position_size: float = 1.0


@dataclass
class Components:
    kinetic: KineticConfig = field(default_factory=KineticConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    main_interval: str = "4h"
    tf_intervals: Tuple[str, ...] = ("4h", "1d")


def build_components(cfg: dict) -> Components:
    """从 yaml 字典构建 Components，接入 spec 参数。"""
    kinetic_cfg = cfg.get("kinetic", {}) or {}
    risk_cfg = cfg.get("risk", {}) or {}
    signal_cfg = cfg.get("signal", {}) or {}
    bt_cfg = cfg.get("backtest", {}) or {}
    zero_axis = cfg.get("zero_axis", {}) or {}

    # zero_axis 段兼容旧配置
    kinetic = KineticConfig(
        ema_period=kinetic_cfg.get("ema_period", zero_axis.get("ema_period", 52)),
        price_dev_threshold=kinetic_cfg.get(
            "price_dev_threshold", zero_axis.get("price_dev_threshold", 0.025)
        ),
        dif_zero_min_pct=kinetic_cfg.get(
            "dif_zero_min_pct", zero_axis.get("dif_zero_min_pct", 0.0015)
        ),
        dif_zero_atr_mult=kinetic_cfg.get(
            "dif_zero_atr_mult", zero_axis.get("dif_zero_atr_mult", 0.5)
        ),
        macd_turn_window=kinetic_cfg.get(
            "macd_turn_window", zero_axis.get("macd_turn_window", 3)
        ),
        tf_concordance_need=kinetic_cfg.get(
            "tf_concordance_need", zero_axis.get("tf_concordance_need", True)
        ),
        tf_concordance_intervals=tuple(
            kinetic_cfg.get(
                "tf_concordance_intervals",
                zero_axis.get("tf_concordance_intervals", ("1d",)),
            )
        ),
        exh_window=kinetic_cfg.get("exh_window", zero_axis.get("exh_window", 8)),
        macd_fast=kinetic_cfg.get("macd_fast", 12),
        macd_slow=kinetic_cfg.get("macd_slow", 26),
        macd_signal=kinetic_cfg.get("macd_signal", 9),
        atr_period=kinetic_cfg.get("atr_period", 14),
        adx_period=kinetic_cfg.get("adx_period", 14),
        vol_ma_period=kinetic_cfg.get("vol_ma_period", 20),
        vol_ratio_threshold=kinetic_cfg.get("vol_ratio_threshold", 1.2),
    )

    risk = RiskConfig(
        stop_atr_mult=risk_cfg.get("stop_atr_mult", 1.5),
        tp_atr_mult=risk_cfg.get("tp_atr_mult", 3.0),
        fee_rate=risk_cfg.get("fee_rate", 0.00075),
        slippage=risk_cfg.get("slippage", 0.0008),
    )

    signal = SignalConfig(
        mode=signal_cfg.get("mode", "lenient"),
        require_vol_confirm=signal_cfg.get("require_vol_confirm", False),
        require_concordance=signal_cfg.get("require_concordance", True),
    )

    backtest = BacktestConfig(
        exit_mode=bt_cfg.get("exit_mode", "kinetic_trail"),
        fee_rate=bt_cfg.get("fee_rate", 0.00075),
        slippage=bt_cfg.get("slippage", 0.0008),
        initial_capital=bt_cfg.get("initial_capital", 100000.0),
        position_size=bt_cfg.get("position_size", 1.0),
    )

    main_interval = cfg.get("main_interval", "4h")
    tf_intervals = tuple(cfg.get("tf_intervals", ("4h", "1d")))

    return Components(
        kinetic=kinetic,
        risk=risk,
        signal=signal,
        backtest=backtest,
        main_interval=main_interval,
        tf_intervals=tf_intervals,
    )
