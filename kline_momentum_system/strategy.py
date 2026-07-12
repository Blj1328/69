"""
宋建毅K线动能理论 - 核心交易策略
============================================
将MACD动能理论系统化为一套完整的量化交易策略
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import config as cfg
import indicators as ind
import signals as sig
import kline_patterns as kp
from risk_manager import RiskManager


class KLineMomentumStrategy:
    """
    宋建毅K线动能理论量化策略
    ============================
    策略逻辑:
      1. 计算MACD动能指标 (DIF/DEA/柱)
      2. 计算多周期均线 (MA5/MA20/MA60)
      3. 计算ADX判断市场状态 (趋势/震荡)
      4. 识别K线形态 (大阳线/锤子线/启明星等)
      5. 综合生成买卖信号 (5级验证)
      6. 风险管理 (ATR止损/仓位管理/移动止损)
    """

    def __init__(self, symbol: str = 'default'):
        self.symbol = symbol
        self.risk_mgr = RiskManager()
        self.data = None
        self.signals_df = None

        # 预计算指标缓存
        self.dif = None
        self.dea = None
        self.macd_bar = None
        self.ma_dict = None
        self.adx = None
        self.atr = None

    def prepare_data(self, df: pd.DataFrame) -> None:
        """准备数据并计算所有指标"""
        self.data = df.copy()
        close = df['close'].values
        open_ = df['open'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values

        # 计算核心指标
        self.dif, self.dea, self.macd_bar = ind.compute_macd(close)
        self.ma_dict = ind.compute_multi_ma(close)
        self.adx = ind.compute_adx(high, low, close)
        self.atr = ind.compute_atr(high, low, close)

        # 生成所有信号
        self.signals_df = sig.generate_all_signals(df)

    def get_signal_at(self, idx: int) -> Dict:
        """
        获取指定位置的交易信号
        返回: {'action': 'buy'/'sell'/'hold', 'strength': int, 'confidence': float, ...}
        """
        if self.signals_df is None or idx < 0 or idx >= len(self.signals_df):
            return {'action': 'hold', 'strength': 0, 'confidence': 0}

        row = self.signals_df.iloc[idx]

        # 买入信号优先
        if row['buy_signal'] and row['buy_strength'] >= 3:
            return {
                'action': 'buy',
                'strength': int(row['buy_strength']),
                'confidence': float(row['buy_confidence']),
                'reason': str(row['buy_reason']),
            }

        # 卖出信号
        if row['sell_signal'] and row['sell_strength'] >= 3:
            return {
                'action': 'sell',
                'strength': int(row['sell_strength']),
                'confidence': float(row['sell_confidence']),
                'reason': str(row['sell_reason']),
            }

        return {'action': 'hold', 'strength': 0, 'confidence': 0}

    def run_backtest(self, df: pd.DataFrame, verbose: bool = True) -> Dict:
        """
        运行回测
        ========
        遍历所有K线，根据信号执行交易，记录每笔交易结果
        """
        self.prepare_data(df)
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        dates = df.index

        trades = []
        equity_curve = []
        in_position = False

        for i in range(len(close)):
            # 更新移动止损
            if in_position:
                self.risk_mgr.update_trailing_stop(self.symbol, close[i])

            # 检查止损止盈
            if in_position:
                stop_result = self.risk_mgr.check_stop_conditions(
                    self.symbol, close[i], low[i])
                if stop_result != 'hold':
                    pnl = self.risk_mgr.close_position(
                        self.symbol, close[i], stop_result)
                    trades.append({
                        'date': dates[i],
                        'action': 'sell',
                        'price': close[i],
                        'pnl': pnl,
                        'reason': stop_result,
                    })
                    in_position = False

            # 获取信号
            signal = self.get_signal_at(i)

            if signal['action'] == 'buy' and not in_position:
                # 计算仓位
                qty = self.risk_mgr.calculate_position_size(
                    close[i], self.atr[i], signal['strength'])
                if qty > 0:
                    self.risk_mgr.open_position(
                        self.symbol, close[i], qty, self.atr[i], dates[i])
                    trades.append({
                        'date': dates[i],
                        'action': 'buy',
                        'price': close[i],
                        'quantity': qty,
                        'strength': signal['strength'],
                        'confidence': signal['confidence'],
                        'reason': signal['reason'],
                    })
                    in_position = True

            elif signal['action'] == 'sell' and in_position:
                pnl = self.risk_mgr.close_position(
                    self.symbol, close[i], 'signal')
                trades.append({
                    'date': dates[i],
                    'action': 'sell',
                    'price': close[i],
                    'pnl': pnl,
                    'reason': signal['reason'],
                })
                in_position = False

            # 记录权益曲线
            equity_curve.append({
                'date': dates[i],
                'equity': self.risk_mgr.current_capital,
                'price': close[i],
            })

        # 回测结束强制平仓
        if in_position:
            pnl = self.risk_mgr.close_position(self.symbol, close[-1], 'end')
            trades.append({
                'date': dates[-1],
                'action': 'sell',
                'price': close[-1],
                'pnl': pnl,
                'reason': '回测结束平仓',
            })

        # 计算回测指标
        summary = self._calculate_backtest_metrics(trades, equity_curve)

        if verbose:
            self._print_summary(summary, trades)

        return {
            'summary': summary,
            'trades': trades,
            'equity_curve': equity_curve,
        }

    def _calculate_backtest_metrics(self, trades: list,
                                    equity_curve: list) -> Dict:
        """计算回测绩效指标"""
        sell_trades = [t for t in trades if t['action'] == 'sell' and 'pnl' in t]
        buy_trades = [t for t in trades if t['action'] == 'buy']
        total_trades = len(sell_trades)
        winning = [t for t in sell_trades if t['pnl'] > 0]
        losing = [t for t in sell_trades if t['pnl'] <= 0]

        win_rate = len(winning) / total_trades if total_trades > 0 else 0
        avg_win = np.mean([t['pnl'] for t in winning]) if winning else 0
        avg_loss = np.mean([t['pnl'] for t in losing]) if losing else 0
        total_pnl = sum(t['pnl'] for t in sell_trades)

        # 盈亏比
        profit_factor = (abs(sum(t['pnl'] for t in winning)) /
                        abs(sum(t['pnl'] for t in losing))) if losing and sum(t['pnl'] for t in losing) != 0 else float('inf')

        # 最大回撤
        equities = [e['equity'] for e in equity_curve]
        peak = equities[0]
        max_dd = 0
        for eq in equities:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            max_dd = max(max_dd, dd)

        # 夏普比率 (简化计算)
        equity_returns = []
        for i in range(1, len(equities)):
            if equities[i-1] > 0:
                equity_returns.append((equities[i] - equities[i-1]) / equities[i-1])
        sharpe = (np.mean(equity_returns) / np.std(equity_returns) * np.sqrt(252)
                  if equity_returns and np.std(equity_returns) > 0 else 0)

        return {
            'total_return': self.risk_mgr.get_total_return(),
            'total_pnl': total_pnl,
            'total_trades': total_trades,
            'winning_trades': len(winning),
            'losing_trades': len(losing),
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_dd,
            'sharpe_ratio': sharpe,
            'final_capital': self.risk_mgr.current_capital,
        }

    def _print_summary(self, summary: Dict, trades: list) -> None:
        """打印回测摘要"""
        print("\n" + "=" * 60)
        print("  宋建毅K线动能理论 - 量化回测报告")
        print("=" * 60)
        print(f"  总收益率:     {summary['total_return']*100:+.2f}%")
        print(f"  总盈亏:       {summary['total_pnl']:+,.2f}")
        print(f"  最终资金:     {summary['final_capital']:,.2f}")
        print(f"  总交易次数:   {summary['total_trades']}")
        print(f"  胜率:         {summary['win_rate']*100:.1f}%")
        print(f"  平均盈利:     {summary['avg_win']:+,.2f}")
        print(f"  平均亏损:     {summary['avg_loss']:+,.2f}")
        print(f"  盈亏比:       {summary['profit_factor']:.2f}")
        print(f"  最大回撤:     {summary['max_drawdown']*100:.2f}%")
        print(f"  夏普比率:     {summary['sharpe_ratio']:.2f}")
        print("=" * 60)

        if trades:
            sell_trades = [t for t in trades if t['action'] == 'sell']
            print(f"\n  最近5笔交易:")
            print(f"  {'日期':<12} {'方向':<6} {'价格':<10} {'盈亏':<12} {'原因'}")
            print(f"  {'-'*55}")
            for t in sell_trades[-5:]:
                pnl_str = f"{t.get('pnl', 0):+,.2f}" if 'pnl' in t else '-'
                print(f"  {str(t['date'])[:10]:<12} {'卖出':<6} {t['price']:<10.2f} {pnl_str:<12} {t['reason'][:20]}")
        print("=" * 60 + "\n")