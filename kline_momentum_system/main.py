#!/usr/bin/env python3
"""
宋建毅K线动能理论 - 自动量化交易系统
============================================
主入口程序

用法:
  # 回测模式 (使用真实数据)
  python main.py --symbol 600519 --start 2023-01-01 --end 2025-12-31

  # 回测模式 (使用模拟数据)
  python main.py --demo

  # 信号分析模式 (查看某只股票当前信号)
  python main.py --symbol 600519 --analyze
"""

import argparse
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg
from data_fetcher import fetch_data, generate_synthetic_data
from strategy import KLineMomentumStrategy


def run_backtest(symbol: str, start: str = None, end: str = None,
                 use_demo: bool = False):
    """运行回测"""
    print(f"\n{'='*60}")
    print(f"  宋建毅K线动能理论 - 量化回测系统")
    print(f"  标的: {symbol}")
    print(f"{'='*60}")

    # 获取数据
    if use_demo:
        print("\n[使用模拟数据]")
        df = generate_synthetic_data(days=500)
    else:
        print(f"\n[获取真实数据] {start} ~ {end}")
        try:
            df = fetch_data(symbol, start, end)
        except Exception as e:
            print(f"获取真实数据失败: {e}")
            print("切换到模拟数据模式...")
            df = generate_synthetic_data(days=500)

    print(f"数据量: {len(df)} 条K线")
    print(f"时间范围: {df.index[0]} ~ {df.index[-1]}")

    if len(df) < 60:
        print("数据量不足 (需要至少60条K线)，请调整时间范围")
        return

    # 运行策略
    strategy = KLineMomentumStrategy(symbol)
    result = strategy.run_backtest(df, verbose=True)

    return result


def analyze_signal(symbol: str):
    """分析当前信号"""
    print(f"\n{'='*60}")
    print(f"  宋建毅K线动能理论 - 信号分析")
    print(f"  标的: {symbol}")
    print(f"{'='*60}")

    try:
        df = fetch_data(symbol, start='2025-01-01')
    except Exception as e:
        print(f"获取数据失败: {e}")
        return

    if len(df) < 60:
        print("数据量不足")
        return

    strategy = KLineMomentumStrategy(symbol)
    strategy.prepare_data(df)

    # 分析最近5个交易日的信号
    print(f"\n最近5个交易日信号分析:")
    print(f"{'日期':<12} {'收盘':<10} {'MACD_DIF':<10} {'买入信号':<10} {'卖出信号':<10} {'信号强度'}")
    print(f"{'-'*65}")

    last_idx = len(df) - 1
    for i in range(max(0, last_idx-4), last_idx+1):
        signal = strategy.get_signal_at(i)
        date_str = str(df.index[i])[:10]
        close = df['close'].iloc[i]
        dif = strategy.dif[i]

        buy_str = '★买入' if signal['action'] == 'buy' else '-'
        sell_str = '★卖出' if signal['action'] == 'sell' else '-'

        print(f"{date_str:<12} {close:<10.2f} {dif:<10.4f} {buy_str:<10} {sell_str:<10} {signal['strength']}")

        if signal['action'] != 'hold':
            print(f"  → 原因: {signal['reason']}")
            print(f"  → 置信度: {signal['confidence']:.1%}")

    # 最新信号
    latest = strategy.get_signal_at(last_idx)
    print(f"\n最新信号: {latest['action'].upper()}")
    if latest['action'] != 'hold':
        print(f"信号强度: {latest['strength']}/12")
        print(f"置信度: {latest['confidence']:.1%}")
        print(f"信号原因: {latest['reason']}")


def main():
    parser = argparse.ArgumentParser(
        description='宋建毅K线动能理论 - 自动量化交易系统')
    parser.add_argument('--symbol', type=str, default='600519',
                        help='股票代码 (默认: 600519 贵州茅台)')
    parser.add_argument('--start', type=str, default=None,
                        help='回测开始日期 (如 2023-01-01)')
    parser.add_argument('--end', type=str, default=None,
                        help='回测结束日期 (如 2025-12-31)')
    parser.add_argument('--demo', action='store_true',
                        help='使用模拟数据回测')
    parser.add_argument('--analyze', action='store_true',
                        help='分析当前信号')

    args = parser.parse_args()

    if args.analyze:
        analyze_signal(args.symbol)
    else:
        run_backtest(args.symbol, args.start, args.end, args.demo)


if __name__ == '__main__':
    main()