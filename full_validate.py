"""
full_validate.py
宋健毅 K线动能理论 - walk-forward 全样本验证

3标的(BTC/ETH/SOL) × 3时段(2024H1/2024H2/2025H1) = 9格
每时段: 前6月样本内 calibrate_thresholds -> 后6月样本外测试
对比3种exit_mode: atr_spec / kinetic_trail (基线) / kinetic_3k (新假设H1)
基线参照: kinetic_trail 9格平均净4.22% sharpe0.48 6/9正
"""
from __future__ import annotations

import copy
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from kmt.config import build_components
from kmt.data import DataFetcher
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest, BacktestConfig
from kmt.risk import RiskConfig


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# (period_name, sample_in_start, sample_in_end, sample_out_start, sample_out_end)
PERIODS = [
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]
EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_3k"]


def fetch_data(fetcher: DataFetcher, symbol: str, start: str, end: str):
    """抓4h主周期 + 1d大级别K线."""
    df4 = fetcher.get(symbol, "4h", start, end)
    df1d = fetcher.get(symbol, "1d", start, end)
    return df4, df1d


def run_cell(df4: pd.DataFrame, df1d: pd.DataFrame, kinetic_cfg, risk_cfg: RiskConfig,
             sample_in_start: str, sample_in_end: str, sample_out_start: str, sample_out_end: str,
             exit_mode: str, signal_col: str = "signal_lenient") -> dict:
    """单格: 样本内标定 -> 样本外测试."""
    # 1. 切样本内, 计算指标用于calibrate
    df4_idx = df4.copy()
    df4_idx["close_time"] = pd.to_datetime(df4_idx["close_time"])

    sample_in_mask = (df4_idx["close_time"] >= pd.Timestamp(sample_in_start, tz="UTC")) & \
                     (df4_idx["close_time"] <= pd.Timestamp(sample_in_end, tz="UTC") + pd.Timedelta(days=1))
    sample_in_df = df4_idx[sample_in_mask].copy()
    if len(sample_in_df) < 100:
        return {"net_return": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0, "max_drawdown": 0.0, "error": "insufficient_sample_in"}

    # 计算样本内指标(需要1d共振)
    sample_in_df = compute_all(sample_in_df, kinetic_cfg, higher_dfs={"1d": df1d})
    # 标定
    cfg_cal = calibrate_thresholds(sample_in_df, copy.deepcopy(kinetic_cfg))

    # 2. 用标定后cfg在全样本(样本内+样本外)计算指标/信号
    full_df = df4_idx.copy()
    full_df = compute_all(full_df, cfg_cal, higher_dfs={"1d": df1d})
    full_df = generate_signals(full_df, cfg_cal)

    # 3. 仅在样本外段回测
    oos_mask = (full_df["close_time"] >= pd.Timestamp(sample_out_start, tz="UTC")) & \
               (full_df["close_time"] <= pd.Timestamp(sample_out_end, tz="UTC") + pd.Timedelta(days=1))
    oos_df = full_df[oos_mask].copy()
    if len(oos_df) < 50:
        return {"net_return": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0, "max_drawdown": 0.0, "error": "insufficient_oos"}

    # 回测起始资金重置
    bt_cfg = BacktestConfig(exit_mode=exit_mode, initial_capital=100_000.0, position_size_pct=0.95)
    res = backtest(oos_df, risk_cfg, bt_cfg, signal_col=signal_col)
    return res["stats"]


def main():
    print("=" * 80)
    print("宋健毅K线动能理论 walk-forward 验证")
    print(f"标的: {SYMBOLS}")
    print(f"时段: {[p[0] for p in PERIODS]}")
    print(f"出场模式: {EXIT_MODES}")
    print("=" * 80)

    cfg = build_components("config.yaml")
    kinetic_base = cfg["kinetic"]
    risk_cfg = cfg["risk"]

    fetcher = DataFetcher()

    # 抓所有数据(一次性)
    print("\n[1/3] 抓取数据...")
    data: dict[str, dict[str, pd.DataFrame]] = {}
    for sym in SYMBOLS:
        # 抓覆盖所有时段的并集: 2023-07-01 ~ 2025-06-30
        df4, df1d = fetch_data(fetcher, sym, "2023-07-01", "2025-07-01")
        data[sym] = {"4h": df4, "1d": df1d}
        print(f"  {sym}: 4h={len(df4)} bars, 1d={len(df1d)} bars")

    # 9格 × 3 mode 回测
    print("\n[2/3] 运行9格 × 3模式 walk-forward...")
    results = []  # list of (symbol, period, mode, stats)
    for sym in SYMBOLS:
        for pname, si_start, si_end, so_start, so_end in PERIODS:
            df4 = data[sym]["4h"]
            df1d = data[sym]["1d"]
            for mode in EXIT_MODES:
                t0 = time.time()
                try:
                    stats = run_cell(
                        df4, df1d, kinetic_base, risk_cfg,
                        si_start, si_end, so_start, so_end,
                        exit_mode=mode,
                    )
                except Exception as e:
                    stats = {"net_return": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0,
                             "max_drawdown": 0.0, "error": str(e)}
                    traceback.print_exc()
                elapsed = time.time() - t0
                stats["symbol"] = sym
                stats["period"] = pname
                stats["mode"] = mode
                results.append(stats)
                print(f"  {sym:8s} {pname:8s} {mode:14s} "
                      f"net={stats.get('net_return',0)*100:+6.2f}% "
                      f"sharpe={stats.get('sharpe',0):+5.2f} "
                      f"trades={stats.get('n_trades',0):3d} "
                      f"win={stats.get('win_rate',0)*100:4.1f}% "
                      f"maxdd={stats.get('max_drawdown',0)*100:6.2f}% "
                      f"({elapsed:.1f}s)")

    # 汇总
    print("\n[3/3] 汇总 (9格平均)")
    print("-" * 80)
    print(f"{'mode':16s} {'avg_net':>9s} {'avg_sharpe':>11s} {'pos_cells':>10s} {'avg_trades':>11s} {'avg_maxdd':>10s}")
    print("-" * 80)
    summary = {}
    for mode in EXIT_MODES:
        rs = [r for r in results if r["mode"] == mode]
        nets = [r.get("net_return", 0) for r in rs]
        shrs = [r.get("sharpe", 0) for r in rs]
        trades = [r.get("n_trades", 0) for r in rs]
        maxdds = [r.get("max_drawdown", 0) for r in rs]
        pos = sum(1 for n in nets if n > 0)
        avg_net = float(np.mean(nets))
        avg_shr = float(np.mean(shrs))
        avg_tr = float(np.mean(trades))
        avg_dd = float(np.mean(maxdds))
        summary[mode] = {
            "avg_net": avg_net, "avg_sharpe": avg_shr,
            "pos_cells": pos, "avg_trades": avg_tr, "avg_maxdd": avg_dd,
            "nets": nets,
        }
        print(f"{mode:16s} {avg_net*100:+8.2f}% {avg_shr:+11.2f} {pos:>3d}/9      {avg_tr:+10.1f} {avg_dd*100:+9.2f}%")

    print("-" * 80)
    base = summary.get("kinetic_trail", {})
    new = summary.get("kinetic_3k", {})
    if base and new:
        print(f"\n基线 kinetic_trail: avg_net={base['avg_net']*100:+.2f}% sharpe={base['avg_sharpe']:+.2f} pos={base['pos_cells']}/9")
        print(f"新假设 kinetic_3k:  avg_net={new['avg_net']*100:+.2f}% sharpe={new['avg_sharpe']:+.2f} pos={new['pos_cells']}/9")
        # 判定: 净>4.22%且sharpe>0.48才保留
        if new["avg_net"] > 0.0422 and new["avg_sharpe"] > 0.48 and \
           new["avg_net"] > base["avg_net"] and new["avg_sharpe"] > base["avg_sharpe"]:
            decision = "保留 kinetic_3k"
        else:
            decision = "回滚 kinetic_3k (未超基线)"
        print(f"决策: {decision}")
        # 达标判定
        if new["avg_net"] >= 0.10 and new["avg_sharpe"] >= 1.0:
            print(f"*** 已达标转监控: net≥10% 且 sharpe≥1.0 ***")

    # 保存结果到CSV
    out_df = pd.DataFrame(results)
    out_df.to_csv("/workspace/walk_forward_results.csv", index=False)
    print(f"\n详细结果已保存: /workspace/walk_forward_results.csv")
    return summary


if __name__ == "__main__":
    main()
