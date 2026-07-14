"""交易所接口: 模拟盘(本地撮合)与币安实盘(需配置API Key)。

实盘仅提供基础下单/查仓能力, 默认 paper 模式, 安全起见 live 需显式开启。
"""
from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass, field
from typing import Optional

import requests


@dataclass
class Order:
    symbol: str
    side: str          # BUY / SELL
    qty: float
    price: Optional[float] = None
    order_id: str = ""
    status: str = "new"
    filled_qty: float = 0.0
    avg_price: float = 0.0


class PaperExchange:
    """模拟盘: 记录持仓与现金, 按市价成交, 用于实盘信号验证。"""

    def __init__(self, initial_cash: float = 10000.0, fee_rate: float = 0.0004):
        self.cash = initial_cash
        self.position = 0.0          # 基础资产数量 (正=多, 负=空)
        self.avg_price = 0.0
        self.fee_rate = fee_rate
        self.orders: list = []

    def market_order(self, symbol: str, side: str, qty: float,
                     price: float) -> Order:
        fee = qty * price * self.fee_rate
        if side == "BUY":
            self.cash -= qty * price + fee
            if self.position >= 0:
                # 加仓/开多
                total_cost = self.avg_price * self.position + price * qty
                self.position += qty
                self.avg_price = total_cost / self.position if self.position else 0
            else:
                # 空头平仓
                self.position += qty
        else:  # SELL
            self.cash += qty * price - fee
            if self.position <= 0:
                total_cost = self.avg_price * abs(self.position) + price * qty
                self.position -= qty
                self.avg_price = total_cost / abs(self.position) if self.position else 0
            else:
                self.position -= qty
        o = Order(symbol=symbol, side=side, qty=qty, price=price,
                  status="filled", filled_qty=qty, avg_price=price)
        self.orders.append(o)
        return o

    def equity(self, price: float) -> float:
        return self.cash + self.position * price


class BinanceExchange:
    """币安现货/合约实盘接口 (REST, 需 API Key)。

    ⚠️ 实盘交易有风险, 请充分测试后小资金验证。本模块默认不自动下单,
       需显式调用 market_order / limit_order。
    """

    def __init__(self, api_key: str, api_secret: str,
                 base_url: str = "https://api.binance.com",
                 testnet: bool = False, trade_type: str = "spot"):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = (base_url if not testnet
                         else "https://testnet.binance.vision")
        self.trade_type = trade_type  # spot / futures
        self.session = requests.Session()
        self.session.headers.update({"X-MBX-APIKEY": api_key})

    def _sign(self, params: dict) -> dict:
        params["timestamp"] = int(time.time() * 1000)
        qs = "&".join(f"{k}={v}" for k, v in params.items())
        sig = hmac.new(self.api_secret.encode(), qs.encode(),
                       hashlib.sha256).hexdigest()
        params["signature"] = sig
        return params

    def _post(self, path: str, params: dict) -> dict:
        url = f"{self.base_url}{path}"
        r = self.session.post(url, params=self._sign(params), timeout=15)
        r.raise_for_status()
        return r.json()

    def _get(self, path: str, params: dict) -> dict:
        url = f"{self.base_url}{path}"
        r = self.session.get(url, params=self._sign(params), timeout=15)
        r.raise_for_status()
        return r.json()

    def market_order(self, symbol: str, side: str, qty: float) -> Order:
        path = "/api/v3/order" if self.trade_type == "spot" else "/fapi/v1/order"
        params = dict(symbol=symbol, side=side, type="MARKET", quantity=qty)
        res = self._post(path, params)
        return Order(symbol=symbol, side=side, qty=qty, order_id=str(res.get("orderId", "")),
                     status=res.get("status", "new"),
                     filled_qty=float(res.get("executedQty", 0) or 0),
                     avg_price=float(res.get("avgPrice", 0) or 0))

    def account(self) -> dict:
        path = "/api/v3/account" if self.trade_type == "spot" else "/fapi/v2/account"
        return self._get(path, {})


def make_exchange(mode: str, cfg: dict, initial_cash: float = 10000.0):
    """工厂: 根据 mode 返回 paper 或 binance 实例。"""
    if mode == "live":
        return BinanceExchange(
            api_key=cfg.get("api_key", ""),
            api_secret=cfg.get("api_secret", ""),
            base_url=cfg.get("base_url", "https://api.binance.com"),
            testnet=cfg.get("testnet", False),
            trade_type=cfg.get("trade_type", "spot"),
        )
    return PaperExchange(initial_cash=initial_cash,
                         fee_rate=cfg.get("fee_rate", 0.0004))
