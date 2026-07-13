#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
币圈量化交易系统 — 归零轴形态策略
Crypto Quant Trading System — Zero-Axis Pattern Strategy

基于宋建毅K线动能理论，专注加密货币永续合约/现货的归零轴形态信号。

模块:
- CryptoDataProvider: 币圈OHLCV数据获取（支持CCXT交易所 + 合成数据回放）
- RiskManager: 仓位、止损、止盈、最大回撤风控
- ZeroAxisStrategy: 策略包装层
- BacktestEngine: 历史回测引擎
- PaperExecutor: 模拟/paper交易执行
"""

import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import pandas as pd

from zero_axis_pattern_engine import (
    ZeroAxisPatternEngine,
    ZeroAxisPatternResult,
    ZeroAxisSignalType,
    aggregate_signals,
    calculate_indicators
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('CryptoQuantSystem')


# ============================================================
# 数据接入层
# ============================================================

class CryptoDataProvider:
    """
    币圈OHLCV数据提供者

    支持两种模式:
    1. live: 通过CCXT连接交易所（需安装ccxt）
    2. synthetic: 合成随机游走数据，用于本地快速验证
    """

    def __init__(self,
                 mode: str = 'synthetic',
                 exchange_id: str = 'binance',
                 symbol: str = 'BTC/USDT:USDT',
                 timeframe: str = '1h',
                 api_key: Optional[str] = None,
                 api_secret: Optional[str] = None):
        self.mode = mode
        self.exchange_id = exchange_id
        self.symbol = symbol
        self.timeframe = timeframe
        self.api_key = api_key
        self.api_secret = api_secret
        self.exchange = None

        if mode == 'live':
            self._init_ccxt()

    def _init_ccxt(self):
        """初始化CCXT交易所连接"""
        try:
            import ccxt
        except ImportError:
            raise ImportError(
                "使用live模式需要安装ccxt: pip install ccxt"
            )

        exchange_class = getattr(ccxt, self.exchange_id)
        config = {
            'enableRateLimit': True,
            'options': {
                'defaultType': 'swap',  # 默认永续合约
            }
        }
        if self.api_key and self.api_secret:
            config['apiKey'] = self.api_key
            config['secret'] = self.api_secret

        self.exchange = exchange_class(config)
        logger.info(f"已初始化交易所: {self.exchange_id}, 标的: {self.symbol}")

    def fetch_ohlcv(self,
                    limit: int = 500,
                    since: Optional[int] = None,
                    end_time: Optional[int] = None) -> pd.DataFrame:
        """获取OHLCV数据"""
        if self.mode == 'live':
            return self._fetch_ccxt_ohlcv(limit, since, end_time)
        else:
            return self._generate_synthetic_data(limit)

    def _fetch_ccxt_ohlcv(self,
                          limit: int,
                          since: Optional[int],
                          end_time: Optional[int]) -> pd.DataFrame:
        """通过CCXT获取K线"""
        if self.exchange is None:
            raise RuntimeError("交易所未初始化")

        params = {}
        if end_time:
            params['until'] = end_time

        data = self.exchange.fetch_ohlcv(
            self.symbol,
            self.timeframe,
            since=since,
            limit=limit,
            params=params
        )

        df = pd.DataFrame(
            data,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df

    def _generate_synthetic_data(self, limit: int = 500) -> pd.DataFrame:
        """
        生成合成币圈价格数据

        生成带趋势、均值回归和波动聚类的随机游走，便于本地验证引擎。
        """
        np.random.seed(42)
        dates = pd.date_range(end=datetime.now(), periods=limit, freq='1h')

        returns = np.random.normal(0.0002, 0.008, limit)
        # 加入趋势阶段
        returns[150:200] += 0.002
        returns[250:300] -= 0.002
        returns[380:420] += 0.0015

        price = 30000 * np.exp(np.cumsum(returns))

        # 生成OHLC
        opens = price * (1 + np.random.normal(0, 0.001, limit))
        closes = price * (1 + np.random.normal(0, 0.0015, limit))
        highs = np.maximum(opens, closes) * (1 + np.abs(np.random.normal(0, 0.004, limit)))
        lows = np.minimum(opens, closes) * (1 - np.abs(np.random.normal(0, 0.004, limit)))
        volumes = np.random.lognormal(10, 0.5, limit)

        df = pd.DataFrame({
            'timestamp': [int(d.timestamp() * 1000) for d in dates],
            'datetime': dates,
            'open': opens,
            'high': highs,
            'low': lows,
            'close': closes,
            'volume': volumes
        })
        return df


# ============================================================
# 风控与仓位管理
# ============================================================

@dataclass
class RiskConfig:
    """风控配置"""
    initial_capital: float = 10000.0      # 初始资金 (USDT)
    risk_per_trade: float = 0.02          # 单笔风险占比
    max_position_size: float = 0.5        # 最大仓位占比
    leverage: float = 1.0                 # 杠杆倍数
    stop_loss_atr_multiplier: float = 2.0 # 止损ATR倍数
    take_profit_atr_multiplier: float = 3.0 # 止盈ATR倍数
    max_daily_loss_pct: float = 0.05      # 单日最大亏损
    max_drawdown_pct: float = 0.15        # 最大回撤
    min_order_size: float = 10.0          # 最小下单金额


class RiskManager:
    """风险管理器"""

    def __init__(self, config: RiskConfig):
        self.config = config
        self.daily_pnl = 0.0
        self.current_drawdown = 0.0
        self.peak_capital = config.initial_capital
        self.last_trade_day = None

    def can_trade(self, current_capital: float) -> Tuple[bool, str]:
        """检查当前是否允许开新仓"""
        if current_capital <= 0:
            return False, "资金已耗尽"

        # 检查回撤
        self.peak_capital = max(self.peak_capital, current_capital)
        dd = (self.peak_capital - current_capital) / self.peak_capital
        if dd > self.config.max_drawdown_pct:
            return False, f"超过最大回撤: {dd:.2%}"

        # 检查单日亏损
        if abs(self.daily_pnl) / self.config.initial_capital > self.config.max_daily_loss_pct:
            return False, f"超过单日最大亏损: {self.daily_pnl:.2f}"

        return True, "OK"

    def reset_daily_pnl(self, current_date: datetime):
        """按日重置盈亏"""
        if self.last_trade_day != current_date.date():
            self.daily_pnl = 0.0
            self.last_trade_day = current_date.date()

    def calculate_position(self,
                           capital: float,
                           entry_price: float,
                           stop_loss: float,
                           direction: str) -> Dict:
        """
        计算仓位大小

        公式: 仓位 = (本金 * 单笔风险) / (|entry - stop| * leverage)
        """
        risk_amount = capital * self.config.risk_per_trade
        price_risk = abs(entry_price - stop_loss)

        if price_risk <= 0:
            return {'size': 0, 'notional': 0, 'reason': '止损间距为零'}

        # 合约数量
        size = risk_amount / (price_risk / entry_price) / self.config.leverage
        notional = size * self.config.leverage

        # 最大仓位限制
        max_notional = capital * self.config.max_position_size * self.config.leverage
        if notional > max_notional:
            size = max_notional / entry_price
            notional = size * entry_price

        # 最小下单限制
        if notional < self.config.min_order_size:
            return {'size': 0, 'notional': 0, 'reason': '低于最小下单金额'}

        return {
            'size': size,
            'notional': notional,
            'risk_amount': risk_amount,
            'leverage': self.config.leverage,
            'direction': direction,
            'reason': 'OK'
        }


# ============================================================
# 策略包装层
# ============================================================

@dataclass
class TradeSignal:
    """标准化交易信号"""
    timestamp: datetime
    direction: str            # LONG / SHORT
    signal_type: str          # 强烈买入/买入/观察买入...
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float
    strength: int
    patterns: List[Dict]
    position: Dict = field(default_factory=dict)


class ZeroAxisStrategy:
    """
    归零轴形态策略

    职责:
    1. 接收OHLCV数据
    2. 计算指标
    3. 调用归零轴引擎
    4. 聚合信号并生成交易指令
    """

    def __init__(self,
                 engine: Optional[ZeroAxisPatternEngine] = None,
                 min_confidence: float = 0.65,
                 min_strength: int = 3,
                 cooldown_bars: int = 5):
        self.engine = engine or ZeroAxisPatternEngine()
        self.min_confidence = min_confidence
        self.min_strength = min_strength
        self.cooldown_bars = cooldown_bars
        self.last_signal_bar = -999

    def on_data(self,
                df: pd.DataFrame,
                bar_index: Optional[int] = None) -> Optional[TradeSignal]:
        """
        处理数据并生成信号

        Args:
            df: 包含open/high/low/close/volume的DataFrame
            bar_index: 当前处理的bar索引，None表示最后一根

        Returns:
            TradeSignal or None
        """
        if len(df) < 55:
            return None

        if bar_index is None:
            bar_index = len(df) - 1

        # 冷却期：避免连续bar重复发单
        if bar_index - self.last_signal_bar < self.cooldown_bars:
            return None

        df = calculate_indicators(df)
        row = df.iloc[bar_index]
        history = df.iloc[max(0, bar_index - 50):bar_index].to_dict('records')

        results = self.engine.detect_all_patterns(
            close=float(row['close']),
            high=float(row['high']),
            low=float(row['low']),
            ema52=float(row['ema52']),
            ema52_prev=float(row['ema52_prev']),
            dif=float(row['dif']),
            dea=float(row['dea']),
            hist=float(row['hist']),
            hist_prev=float(row['hist_prev']),
            atr=float(row['atr']),
            volume=float(row['volume']),
            volume_avg=float(row['volume_avg']),
            history=history
        )

        results = [r for r in results if r.confidence >= self.min_confidence
                   and r.strength >= self.min_strength]

        if not results:
            return None

        aggregated = aggregate_signals(results, min_strength=self.min_strength)
        if aggregated['direction'] == 'NONE':
            return None

        chosen = aggregated['chosen_pattern']

        # 使用引擎的止盈止损（dict keys 来自 to_dict: tp1/tp2/tp3）
        stop_loss = chosen['stop_loss']
        take_profit = chosen['tp2']

        self.last_signal_bar = bar_index

        return TradeSignal(
            timestamp=row.get('datetime', pd.Timestamp.now()),
            direction=aggregated['direction'],
            signal_type=aggregated['signal'],
            entry_price=chosen['entry_price'],
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=aggregated['confidence'],
            strength=aggregated['strength'],
            patterns=aggregated['patterns']
        )


# ============================================================
# 模拟执行器
# ============================================================

@dataclass
class Position:
    """持仓"""
    direction: str
    entry_price: float
    size: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    notional: float


@dataclass
class TradeRecord:
    """交易记录"""
    entry_time: datetime
    exit_time: datetime
    direction: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    pnl_pct: float
    exit_reason: str


class PaperExecutor:
    """模拟/paper交易执行器"""

    def __init__(self,
                 risk_manager: RiskManager,
                 fee_rate: float = 0.0005,    # 币圈taker费率约0.05%
                 slippage: float = 0.0001):   # 滑点
        self.risk = risk_manager
        self.fee_rate = fee_rate
        self.slippage = slippage
        self.position: Optional[Position] = None
        self.trade_history: List[TradeRecord] = []
        self.capital = risk_manager.config.initial_capital

    def update_capital(self, pnl: float):
        """更新资金和盈亏"""
        self.capital += pnl
        self.risk.daily_pnl += pnl

    def open_position(self, signal: TradeSignal) -> bool:
        """根据信号开单"""
        can_trade, reason = self.risk.can_trade(self.capital)
        if not can_trade:
            logger.warning(f"风控禁止开单: {reason}")
            return False

        if self.position is not None:
            return False

        pos = self.risk.calculate_position(
            self.capital,
            signal.entry_price,
            signal.stop_loss,
            signal.direction
        )

        if pos['size'] <= 0:
            logger.warning(f"无法开单: {pos['reason']}")
            return False

        entry_price = signal.entry_price * (1 + self.slippage) \
            if signal.direction == 'LONG' else signal.entry_price * (1 - self.slippage)

        fee = pos['notional'] * self.fee_rate
        self.capital -= fee

        self.position = Position(
            direction=signal.direction,
            entry_price=entry_price,
            size=pos['size'],
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            entry_time=signal.timestamp,
            notional=pos['notional']
        )

        logger.info(
            f"开单 {signal.direction} | 价格:{entry_price:.2f} | "
            f"数量:{pos['size']:.6f} | 名义:{pos['notional']:.2f} | "
            f"SL:{signal.stop_loss:.2f} | TP:{signal.take_profit:.2f} | "
            f"信号:{signal.signal_type}"
        )
        return True

    def check_position(self, row: pd.Series) -> Optional[TradeRecord]:
        """检查持仓是否触发止损/止盈"""
        if self.position is None:
            return None

        high = float(row['high'])
        low = float(row['low'])
        close = float(row['close'])
        current_time = row.get('datetime', pd.Timestamp.now())
        pos = self.position

        exit_price = None
        exit_reason = None

        if pos.direction == 'LONG':
            if low <= pos.stop_loss:
                exit_price = min(close, pos.stop_loss)
                exit_reason = 'STOP_LOSS'
            elif high >= pos.take_profit:
                exit_price = max(close, pos.take_profit)
                exit_reason = 'TAKE_PROFIT'
        else:
            if high >= pos.stop_loss:
                exit_price = max(close, pos.stop_loss)
                exit_reason = 'STOP_LOSS'
            elif low <= pos.take_profit:
                exit_price = min(close, pos.take_profit)
                exit_reason = 'TAKE_PROFIT'

        if exit_price is None:
            return None

        # 平仓
        if pos.direction == 'LONG':
            pnl = (exit_price - pos.entry_price) * pos.size
        else:
            pnl = (pos.entry_price - exit_price) * pos.size

        fee = pos.notional * self.fee_rate
        pnl -= fee
        pnl_pct = pnl / self.risk.config.initial_capital

        self.update_capital(pnl)
        self.position = None

        record = TradeRecord(
            entry_time=pos.entry_time,
            exit_time=current_time,
            direction=pos.direction,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size=pos.size,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=exit_reason
        )
        self.trade_history.append(record)

        logger.info(
            f"平仓 {exit_reason} | 方向:{pos.direction} | "
            f"入场:{pos.entry_price:.2f} | 出场:{exit_price:.2f} | "
            f"盈亏:{pnl:.2f} ({pnl_pct:.2%})"
        )
        return record


# ============================================================
# 回测引擎
# ============================================================

class BacktestEngine:
    """归零轴策略回测引擎"""

    def __init__(self,
                 strategy: ZeroAxisStrategy,
                 executor: PaperExecutor):
        self.strategy = strategy
        self.executor = executor
        self.equity_curve: List[Dict] = []
        self.signals: List[TradeSignal] = []

    def run(self, df: pd.DataFrame) -> Dict:
        """
        运行回测

        Args:
            df: OHLCV DataFrame

        Returns:
            回测统计结果
        """
        logger.info(f"开始回测，数据条数: {len(df)}")

        for i in range(55, len(df)):
            row = df.iloc[i]
            current_time = row.get('datetime', pd.Timestamp.now())

            self.executor.risk.reset_daily_pnl(current_time)

            # 先检查持仓
            if self.executor.position is not None:
                self.executor.check_position(row)

            # 无持仓时生成信号
            if self.executor.position is None:
                signal = self.strategy.on_data(df, bar_index=i)
                if signal:
                    self.signals.append(signal)
                    self.executor.open_position(signal)

            # 记录权益
            self.equity_curve.append({
                'timestamp': current_time,
                'equity': self.executor.capital,
                'price': float(row['close'])
            })

        # 强制平掉最后一根bar的持仓
        if self.executor.position is not None:
            last_row = df.iloc[-1]
            exit_price = float(last_row['close'])
            pos = self.executor.position
            if pos.direction == 'LONG':
                pnl = (exit_price - pos.entry_price) * pos.size
            else:
                pnl = (pos.entry_price - exit_price) * pos.size
            fee = pos.notional * self.executor.fee_rate
            pnl -= fee
            self.executor.update_capital(pnl)
            self.executor.trade_history.append(TradeRecord(
                entry_time=pos.entry_time,
                exit_time=last_row.get('datetime', pd.Timestamp.now()),
                direction=pos.direction,
                entry_price=pos.entry_price,
                exit_price=exit_price,
                size=pos.size,
                pnl=pnl,
                pnl_pct=pnl / self.executor.risk.config.initial_capital,
                exit_reason='END_OF_DATA'
            ))
            self.executor.position = None

        return self._calculate_stats()

    def _calculate_stats(self) -> Dict:
        """计算回测统计指标"""
        if not self.equity_curve:
            return {}

        equity = pd.DataFrame(self.equity_curve)
        initial = self.executor.risk.config.initial_capital
        final = self.executor.capital
        total_return = (final - initial) / initial

        trades = self.executor.trade_history
        n_trades = len(trades)
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]

        win_rate = len(wins) / n_trades if n_trades > 0 else 0
        avg_win = np.mean([t.pnl for t in wins]) if wins else 0
        avg_loss = np.mean([t.pnl for t in losses]) if losses else 0
        profit_factor = abs(sum(t.pnl for t in wins) / sum(t.pnl for t in losses)) \
            if losses and sum(t.pnl for t in losses) != 0 else float('inf')

        # 最大回撤
        equity['peak'] = equity['equity'].cummax()
        equity['drawdown'] = (equity['equity'] - equity['peak']) / equity['peak']
        max_drawdown = equity['drawdown'].min()

        return {
            'initial_capital': initial,
            'final_capital': round(final, 2),
            'total_return': round(total_return, 4),
            'total_return_pct': f"{total_return:.2%}",
            'max_drawdown': round(max_drawdown, 4),
            'max_drawdown_pct': f"{max_drawdown:.2%}",
            'total_trades': n_trades,
            'win_rate': round(win_rate, 4),
            'win_rate_pct': f"{win_rate:.2%}",
            'avg_win': round(avg_win, 2),
            'avg_loss': round(avg_loss, 2),
            'profit_factor': round(profit_factor, 2),
            'num_signals': len(self.signals)
        }


# ============================================================
# 实时/paper交易循环骨架
# ============================================================

class LiveTrader:
    """实盘/paper交易循环骨架"""

    def __init__(self,
                 data_provider: CryptoDataProvider,
                 strategy: ZeroAxisStrategy,
                 executor: PaperExecutor,
                 check_interval_seconds: int = 60):
        self.data_provider = data_provider
        self.strategy = strategy
        self.executor = executor
        self.check_interval = check_interval_seconds

    def run_once(self, lookback: int = 200) -> Optional[TradeSignal]:
        """运行一次交易检查"""
        df = self.data_provider.fetch_ohlcv(limit=lookback)

        if self.executor.position is not None:
            self.executor.check_position(df.iloc[-1])

        if self.executor.position is not None:
            return None

        signal = self.strategy.on_data(df)
        if signal:
            self.executor.open_position(signal)
        return signal

    def run_loop(self, max_iterations: Optional[int] = None):
        """持续运行（简版骨架，实际需接入异步调度）"""
        import time
        count = 0
        while True:
            if max_iterations and count >= max_iterations:
                break
            try:
                self.run_once()
            except Exception as e:
                logger.error(f"交易循环异常: {e}")
            count += 1
            time.sleep(self.check_interval)


if __name__ == '__main__':
    # 本地回测示例
    provider = CryptoDataProvider(mode='synthetic')
    df = provider.fetch_ohlcv(limit=500)

    engine = ZeroAxisPatternEngine()
    strategy = ZeroAxisStrategy(engine=engine, min_confidence=0.65, min_strength=3)
    risk = RiskManager(RiskConfig(initial_capital=10000, risk_per_trade=0.02))
    executor = PaperExecutor(risk_manager=risk)
    backtest = BacktestEngine(strategy=strategy, executor=executor)

    stats = backtest.run(df)
    print("\n========== 回测结果 ==========")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    print(f"\n最近3条交易记录:")
    for t in executor.trade_history[-3:]:
        print(f"  {t.exit_reason} {t.direction} | 盈亏:{t.pnl:.2f}")
