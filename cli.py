#!/usr/bin/env python3
"""宋健毅 K线动能理论 · 币圈自动量化交易系统 CLI

用法:
  python cli.py backtest                 # 回测 (默认 BTCUSDT 1h)
  python cli.py signal                   # 最新一根K线实时信号
  python cli.py signal --symbol ETHUSDT  # 指定交易对
  python cli.py plot                     # 生成策略图与资金曲线
  python cli.py theory                   # 打印理论要点

选项:
  --config PATH          配置文件路径 (默认 ./config.yaml)
  --symbol SYM           交易对
  --interval IV          主周期
  --start, --end DATE    回测区间
  --capital N            初始资金
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from kmt.config import load_config, build_components
from kmt.backtest import Backtester
from kmt.strategy import KineticZeroAxisStrategy
from kmt.visualize import plot_strategy, plot_equity
from kmt.data import DataFetcher


THEORY_TEXT = """
============================================================
 宋健毅 《K线动能理论》 核心要点 (公开资料整理)
============================================================
【0号K线】
  上涨中: 首根"高点未创新高"的K线 = 多头喘息信号
  下跌中: 首根"低点未创新低"的K线 = 空头衰竭信号

【3号K线 / 动能线】
  从0号K线向前倒推第3根:
    其最低价 = 上涨动能底线 (支撑, 跌破即趋势破坏)
    其最高价 = 下跌动能警戒线 (阻力, 突破即反转进场)

【归零轴】
  动能振荡器(如MACD-DIF)的零轴为多空分水岭:
    零轴上方 = 多头主导, 回调不破零轴 = 健康休整
    零轴下方 = 空头主导, 反抽不上零轴 = 弱势反弹
  归零轴形态 = 趋势中动能回踩零轴后重新转折, 顺势二次启动点

【多周期共振】
  日/周/月线同步归零轴 = 关键变盘节点 (四线理论)

【辅助过滤】
  - 收盘价确认 (避免盘中假突破)
  - 成交量配合 (缩量洗盘 / 放量突破)
  - 仅适用单边趋势, 震荡市慎用
  - 动能背离预警 (顶/底背离)

注: 以上为公开理论要点的工程化实现, 仅供学习研究, 不构成投资建议。
    币圈风险极高, 实盘需充分测试并严格风控。
============================================================
"""


def cmd_theory(args):
    print(THEORY_TEXT)


def cmd_signal(args):
    cfg = load_config(args.config)
    kcfg, scfg, rcfg, fetcher = build_components(cfg)
    strat = KineticZeroAxisStrategy(kcfg, scfg, rcfg, fetcher)
    symbol = args.symbol or cfg["symbol"]["name"]
    interval = args.interval or cfg["symbol"]["main_interval"]
    tfs = tuple(cfg["symbol"]["tf_intervals"])
    print(f"获取 {symbol} {interval} 实时信号 (多周期 {tfs}) ...")
    res = strat.latest_signal(symbol, interval, tfs,
                              lookback_bars=args.lookback)
    print("\n========== 最新信号 ==========")
    print(f"时间        : {res.get('time')}")
    print(f"最新价      : {res.get('close'):.4f}")
    print(f"信号        : {_sig_text(res.get('signal', 0))}")
    print(f"多头得分    : {res.get('long_score', 0):.3f}")
    print(f"空头得分    : {res.get('short_score', 0):.3f}")
    print(f"DIF(归零轴) : {res.get('dif', 0):.4f}")
    print(f"动能底线    : {_fmt(res.get('kinetic_bottom'))}")
    print(f"动能警戒线  : {_fmt(res.get('kinetic_warning'))}")
    print(f"形态说明    : {res.get('reason')}")
    print("==================================")


def cmd_backtest(args):
    cfg = load_config(args.config)
    kcfg, scfg, rcfg, fetcher = build_components(cfg)
    symbol = args.symbol or cfg["symbol"]["name"]
    interval = args.interval or cfg["symbol"]["main_interval"]
    tfs = tuple(cfg["symbol"]["tf_intervals"])
    start = args.start or cfg["backtest"]["start"]
    end = args.end or cfg["backtest"]["end"]
    capital = args.capital or cfg["backtest"]["initial_capital"]

    print(f"回测 {symbol} {interval}  [{start} ~ {end}]  初始资金 {capital}")
    print("抓取主周期数据 ...")
    main_df = fetcher.fetch_ohlcv(symbol, interval, start, end)
    if main_df.empty:
        print("!! 主周期数据为空, 终止。"); return
    print(f"主周期 {len(main_df)} 根K线")
    print("抓取多周期数据 ...")
    multi_tf = {interval: main_df}
    for iv in tfs:
        if iv == interval:
            continue
        multi_tf[iv] = fetcher.fetch_ohlcv(symbol, iv, start, end)
        print(f"  {iv}: {len(multi_tf[iv])} 根")

    bt = Backtester(kcfg, scfg, rcfg)
    result = bt.run(main_df, multi_tf, initial_capital=capital, progress=True)
    _print_metrics(result)

    if args.plot:
        _do_plot(cfg, kcfg, scfg, rcfg, fetcher, symbol, interval, tfs,
                 start, end, main_df, result)


def cmd_plot(args):
    cfg = load_config(args.config)
    kcfg, scfg, rcfg, fetcher = build_components(cfg)
    symbol = args.symbol or cfg["symbol"]["name"]
    interval = args.interval or cfg["symbol"]["main_interval"]
    tfs = tuple(cfg["symbol"]["tf_intervals"])
    start = args.start or (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    end = args.end or None
    main_df = fetcher.fetch_ohlcv(symbol, interval, start, end)
    if main_df.empty:
        print("!! 数据为空"); return
    # 信号
    from kmt.signals import SignalEngine
    eng = SignalEngine(kcfg, scfg)
    scores = eng.generate(main_df, {interval: main_df})
    out1 = plot_strategy(main_df, scores, kcfg, n_bars=200,
                         save_path=f"{symbol}_{interval}_strategy.png",
                         title=f"{symbol} {interval} 归零轴形态策略")
    print(f"策略图已保存: {out1}")


def _do_plot(cfg, kcfg, scfg, rcfg, fetcher, symbol, interval, tfs,
             start, end, main_df, result):
    from kmt.signals import SignalEngine
    eng = SignalEngine(kcfg, scfg)
    scores = eng.generate(main_df, {interval: main_df})
    p1 = plot_strategy(main_df, scores, kcfg, n_bars=300,
                       save_path=f"{symbol}_{interval}_strategy.png",
                       title=f"{symbol} {interval} 归零轴形态策略")
    p2 = plot_equity(result.equity_curve, result.trades,
                     save_path=f"{symbol}_{interval}_equity.png")
    print(f"\n策略图: {p1}\n资金曲线: {p2}")


def _print_metrics(result):
    m = result.metrics
    print("\n========== 回测绩效 ==========")
    print(f"交易次数    : {m.get('n_trades', 0)}")
    print(f"胜率        : {m.get('win_rate', 0)*100:.2f}%")
    print(f"总收益      : {m.get('total_return', 0)*100:.2f}%")
    print(f"年化收益    : {m.get('annual_return', 0)*100:.2f}%")
    print(f"年化波动    : {m.get('annual_vol', 0)*100:.2f}%")
    print(f"夏普比率    : {m.get('sharpe', 0):.3f}")
    print(f"最大回撤    : {m.get('max_drawdown', 0)*100:.2f}%")
    print(f"卡尔玛比率  : {m.get('calmar', 0):.3f}")
    print(f"盈亏比(PF)  : {m.get('profit_factor', 0):.3f}")
    print(f"平均盈利    : {m.get('avg_win', 0):.2f}")
    print(f"平均亏损    : {m.get('avg_loss', 0):.2f}")
    print(f"单笔期望    : {m.get('expectancy', 0):.2f}")
    print(f"最终权益    : {m.get('final_equity', 0):.2f}")
    print("==============================")
    if result.trades:
        print("\n最近 5 笔交易:")
        print(f"{'入场时间':<20}{'方向':<6}{'入场价':<12}{'出场价':<12}{'盈亏%':<10}{'原因'}")
        for t in result.trades[-5:]:
            side = "多" if t.side == 1 else "空"
            print(f"{str(t.entry_time):<20}{side:<6}{t.entry_price:<12.2f}"
                  f"{t.exit_price:<12.2f}{t.pnl_pct*100:<10.2f}{t.exit_reason}")


def _sig_text(s: int) -> str:
    return {1: "做多 🚀", -1: "做空 📉", 0: "空仓观望 ⏸"}.get(s, "未知")


def _fmt(v):
    return f"{v:.4f}" if v is not None else "无"


def build_parser():
    p = argparse.ArgumentParser(
        description="宋健毅K线动能理论 · 币圈自动量化交易系统")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("theory", help="打印理论要点")
    sp.set_defaults(func=cmd_theory)

    sp = sub.add_parser("signal", help="实时信号")
    sp.add_argument("--symbol"); sp.add_argument("--interval")
    sp.add_argument("--lookback", type=int, default=1500)
    sp.set_defaults(func=cmd_signal)

    sp = sub.add_parser("backtest", help="回测")
    sp.add_argument("--symbol"); sp.add_argument("--interval")
    sp.add_argument("--start"); sp.add_argument("--end")
    sp.add_argument("--capital", type=float)
    sp.add_argument("--plot", action="store_true", help="同时输出图表")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("plot", help="生成策略图")
    sp.add_argument("--symbol"); sp.add_argument("--interval")
    sp.add_argument("--start"); sp.add_argument("--end")
    sp.set_defaults(func=cmd_plot)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
