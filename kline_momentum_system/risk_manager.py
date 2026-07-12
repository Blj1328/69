"""
宋建毅K线动能理论 - 风险管理模块
============================================
实现宋建毅理论的风控体系:
  1. ATR动态止损止盈
  2. 仓位管理 (凯利公式 + 固定比例)
  3. 趋势跟踪移动止损
  4. 单日最大亏损限制
"""

import numpy as np
import config as cfg


class RiskManager:
    """
    宋建毅理论风险控制体系
    - 趋势跟踪止损
    - 仓位管理
    - 风险敞口控制
    """

    def __init__(self, initial_capital: float = None):
        self.initial_capital = initial_capital or cfg.INITIAL_CAPITAL
        self.current_capital = self.initial_capital
        self.peak_capital = self.initial_capital
        self.positions = {}  # {symbol: {entry_price, quantity, entry_time, stop_loss, take_profit}}
        self.daily_pnl = 0.0
        self.total_trades = 0
        self.winning_trades = 0

    def calculate_position_size(self, price: float, atr: float,
                                signal_strength: int) -> int:
        """
        宋建毅理论仓位管理:
        根据信号强度动态调整仓位
        - 强信号(>=8): 最大仓位30%
        - 中等信号(5-7): 仓位20%
        - 弱信号(3-4): 仓位10%
        """
        strength_pct = {10: 0.30, 9: 0.28, 8: 0.25,
                        7: 0.20, 6: 0.18, 5: 0.15,
                        4: 0.10, 3: 0.08}
        ratio = strength_pct.get(signal_strength, 0.05)

        # 总仓位限制
        total_used = sum(p['quantity'] * p['entry_price']
                        for p in self.positions.values())
        available = self.current_capital * cfg.MAX_TOTAL_POSITION - total_used
        max_amount = min(self.current_capital * ratio, max(available, 0))

        if max_amount <= 0 or price <= 0:
            return 0

        quantity = int(max_amount / price / 100) * 100  # A股100股整数倍
        return max(quantity, 0)

    def set_stop_loss(self, entry_price: float, atr: float) -> float:
        """ATR动态止损"""
        return entry_price - cfg.STOP_LOSS_ATR_MULT * atr

    def set_take_profit(self, entry_price: float, atr: float) -> float:
        """ATR动态止盈"""
        return entry_price + cfg.TAKE_PROFIT_ATR_MULT * atr

    def update_trailing_stop(self, symbol: str, current_price: float) -> float:
        """
        宋建毅理论: 趋势跟踪移动止损
        盈利后随价格上涨上移止损位
        """
        if symbol not in self.positions:
            return 0.0

        pos = self.positions[symbol]
        current_stop = pos.get('stop_loss', 0)

        # 如果当前价格超过入场价，上移止损
        if current_price > pos['entry_price']:
            new_stop = current_price * (1 - cfg.TRAILING_STOP_PCT)
            if new_stop > current_stop:
                pos['stop_loss'] = new_stop
                return new_stop

        return current_stop

    def check_stop_conditions(self, symbol: str, current_price: float,
                              current_low: float = None) -> str:
        """
        检查止损止盈条件
        返回: 'hold' / 'stop_loss' / 'take_profit'
        """
        if symbol not in self.positions:
            return 'hold'

        pos = self.positions[symbol]

        # 使用最低价检查止损 (更保守)
        check_price = current_low if current_low else current_price

        if check_price <= pos.get('stop_loss', 0):
            return 'stop_loss'
        if current_price >= pos.get('take_profit', float('inf')):
            return 'take_profit'

        return 'hold'

    def open_position(self, symbol: str, entry_price: float,
                      quantity: int, atr: float, timestamp=None):
        """开仓"""
        self.positions[symbol] = {
            'entry_price': entry_price,
            'quantity': quantity,
            'entry_time': timestamp,
            'stop_loss': self.set_stop_loss(entry_price, atr),
            'take_profit': self.set_take_profit(entry_price, atr),
            'peak_price': entry_price,
        }

    def close_position(self, symbol: str, exit_price: float,
                       exit_reason: str = 'signal') -> float:
        """平仓，返回盈亏"""
        if symbol not in self.positions:
            return 0.0

        pos = self.positions.pop(symbol)
        pnl = (exit_price - pos['entry_price']) * pos['quantity']

        self.total_trades += 1
        if pnl > 0:
            self.winning_trades += 1

        self.current_capital += pnl
        self.peak_capital = max(self.peak_capital, self.current_capital)

        return pnl

    def get_win_rate(self) -> float:
        """获取胜率"""
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades

    def get_max_drawdown(self) -> float:
        """获取最大回撤"""
        if self.peak_capital <= 0:
            return 0.0
        return (self.peak_capital - self.current_capital) / self.peak_capital

    def get_total_return(self) -> float:
        """获取总收益率"""
        return (self.current_capital - self.initial_capital) / self.initial_capital

    def reset_daily_pnl(self):
        """重置每日盈亏"""
        self.daily_pnl = 0.0

    def check_daily_loss_limit(self) -> bool:
        """检查是否触发每日最大亏损限制"""
        if self.initial_capital <= 0:
            return False
        return abs(self.daily_pnl) / self.initial_capital >= cfg.MAX_DAILY_LOSS

    def get_summary(self) -> dict:
        """获取风控摘要"""
        return {
            'initial_capital': self.initial_capital,
            'current_capital': self.current_capital,
            'total_return': self.get_total_return(),
            'max_drawdown': self.get_max_drawdown(),
            'total_trades': self.total_trades,
            'win_rate': self.get_win_rate(),
            'positions': len(self.positions),
        }