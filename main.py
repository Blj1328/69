#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
归零轴形态策略 — 币圈量化交易系统入口

用法:
    python main.py --mode backtest
    python main.py --mode live --exchange binance --symbol BTC/USDT:USDT --timeframe 1h
"""

import argparse
import json
import logging

from crypto_quant_system import (
    CryptoDataProvider,
    ZeroAxisStrategy,
    ZeroAxisPatternEngine,
    RiskManager,
    RiskConfig,
    PaperExecutor,
    BacktestEngine,
    LiveTrader
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('Main')


def run_backtest(args):
    """运行本地回测"""
    provider = CryptoDataProvider(mode='synthetic')
    df = provider.fetch_ohlcv(limit=args.bars)

    engine = ZeroAxisPatternEngine(config={
        'price_deviation': 0.025,
        'macd_deviation': 0.15,
    })

    strategy = ZeroAxisStrategy(
        engine=engine,
        min_confidence=args.min_confidence,
        min_strength=args.min_strength,
        cooldown_bars=args.cooldown
    )

    risk = RiskManager(RiskConfig(
        initial_capital=args.capital,
        risk_per_trade=args.risk_per_trade,
        leverage=args.leverage,
        max_drawdown_pct=args.max_drawdown
    ))

    executor = PaperExecutor(risk_manager=risk)
    backtest = BacktestEngine(strategy=strategy, executor=executor)

    stats = backtest.run(df)

    print("\n========== 回测统计 ==========")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    print("\n========== 最近5笔交易 ==========")
    for t in executor.trade_history[-5:]:
        print(
            f"{t.exit_time} | {t.direction} | "
            f"入:{t.entry_price:.2f} 出:{t.exit_price:.2f} | "
            f"盈亏:{t.pnl:.2f} ({t.pnl_pct:.2%}) | {t.exit_reason}"
        )


def run_live(args):
    """运行实盘/paper交易（骨架）"""
    provider = CryptoDataProvider(
        mode='live',
        exchange_id=args.exchange,
        symbol=args.symbol,
        timeframe=args.timeframe
    )

    engine = ZeroAxisPatternEngine()
    strategy = ZeroAxisStrategy(
        engine=engine,
        min_confidence=args.min_confidence,
        min_strength=args.min_strength,
        cooldown_bars=args.cooldown
    )

    risk = RiskManager(RiskConfig(
        initial_capital=args.capital,
        risk_per_trade=args.risk_per_trade,
        leverage=args.leverage
    ))

    executor = PaperExecutor(risk_manager=risk)
    trader = LiveTrader(
        data_provider=provider,
        strategy=strategy,
        executor=executor,
        check_interval_seconds=args.interval
    )

    logger.info("启动实时交易循环...")
    trader.run_loop(max_iterations=args.max_iterations)


def main():
    parser = argparse.ArgumentParser(
        description='归零轴形态币圈量化交易系统'
    )
    parser.add_argument(
        '--mode', choices=['backtest', 'live'], default='backtest',
        help='运行模式: backtest(回测) / live(实盘/paper)'
    )
    parser.add_argument('--bars', type=int, default=500, help='回测K线数量')
    parser.add_argument('--capital', type=float, default=10000.0, help='初始资金')
    parser.add_argument('--risk-per-trade', type=float, default=0.02, help='单笔风险占比')
    parser.add_argument('--leverage', type=float, default=1.0, help='杠杆倍数')
    parser.add_argument('--min-confidence', type=float, default=0.65, help='最低置信度')
    parser.add_argument('--min-strength', type=int, default=3, help='最低星级')
    parser.add_argument('--cooldown', type=int, default=5, help='信号冷却bar数')
    parser.add_argument('--max-drawdown', type=float, default=0.15, help='最大回撤')

    # 实盘参数
    parser.add_argument('--exchange', type=str, default='binance', help='交易所ID')
    parser.add_argument('--symbol', type=str, default='BTC/USDT:USDT', help='交易对')
    parser.add_argument('--timeframe', type=str, default='1h', help='K线周期')
    parser.add_argument('--interval', type=int, default=60, help='检查间隔秒数')
    parser.add_argument('--max-iterations', type=int, default=None, help='最大循环次数')

    args = parser.parse_args()

    if args.mode == 'backtest':
        run_backtest(args)
    else:
        run_live(args)


if __name__ == '__main__':
    main()
