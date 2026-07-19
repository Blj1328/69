"""walk-forward 验证: 3标的(BTC/ETH/SOL) × 3时段(2024H1/2024H2/2025H1) × 3出场模式.
- 每时段: 样本内前6月 calibrate_thresholds -> 样本外测试.
- 对比 atr_spec / kinetic_trail (ATR-rolling, 旧基线) / kinetic_spec (宋健毅原始0号K线定义, 新假设).
"""
from __future__ import annotations

import time
from copy import deepcopy
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from kmt.config import load_config
from kmt.data import DataFetcher
from kmt.indicators import calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import BacktestConfig, run_backtest


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
MAIN_IV = "4h"
TF_IV = "1d"

# (name, sample_start, sample_end, test_start, test_end)
# 样本内6个月标定, 样本外6个月测试
PERIODS = [
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]

EXIT_MODES = ["atr_spec", "kinetic_trail"]


def to_ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def fetch_period(fetcher: DataFetcher, symbol: str, start: str, end: str) -> pd.DataFrame:
    df = fetcher.klines(symbol, MAIN_IV, to_ms(start), to_ms(end))
    if df.empty:
        return df
    tf = fetcher.resample_to(df, TF_IV)
    return df, tf


def slice_by_time(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    s, e = to_ms(start), to_ms(end)
    return df[(df["open_time"] >= s) & (df["open_time"] < e)].reset_index(drop=True)


def slice_tf_by_time(tf: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    s, e = to_ms(start), to_ms(end)
    return tf[(tf["close_time"] < e)].reset_index(drop=True)


def run_one(symbol: str, period: tuple, fetcher: DataFetcher, base_cfg: dict) -> dict:
    name, ss, se, ts, te = period
    print(f"  [{symbol} {name}] fetching {ss} -> {te} ...", flush=True)
    df_full, tf_full = fetch_period(fetcher, symbol, ss, te)
    if df_full.empty:
        print(f"    no data", flush=True)
        return {}

    df_sample = slice_by_time(df_full, ss, se)
    df_test = slice_by_time(df_full, ts, te)
    tf_sample = slice_tf_by_time(tf_full, ss, se)
    tf_test = slice_tf_by_time(tf_full, ts, te)

    results = {}
    for mode in EXIT_MODES:
        # 每个模式独立标定 (kinetic config 不依赖 mode, 但 calibrate 是基于样本内数据)
        k_cfg = deepcopy(base_cfg["kinetic"])
        calibrate_thresholds(df_sample, k_cfg)

        # 样本外测试信号
        sig_df = generate_signals(df_test, {TF_IV: tf_test}, k_cfg, base_cfg["signals"])
        if sig_df["signal"].abs().sum() == 0:
            results[mode] = {"net_pct": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0}
            continue

        bt_cfg = BacktestConfig(
            exit_mode=mode,
            risk=deepcopy(base_cfg["risk"]),
            initial_capital=base_cfg["backtest"].initial_capital,
            position_size_pct=base_cfg["backtest"].position_size_pct,
        )
        res = run_backtest(sig_df, bt_cfg)
        results[mode] = {
            "net_pct": res["net_pct"],
            "sharpe": res["sharpe"],
            "n_trades": res["n_trades"],
            "win_rate": res["win_rate"],
        }
        print(f"    {mode:>14}: net={res['net_pct']:6.2f}%  sharpe={res['sharpe']:5.2f}  n={res['n_trades']:3d}  win={res['win_rate']:.2f}", flush=True)
    return results


def main():
    base_cfg = load_config("/workspace/config.yaml")
    fetcher = DataFetcher()

    # 9格: 3 symbols × 3 periods
    grid = {}  # {(symbol, period_name): {mode: metrics}}
    for period in PERIODS:
        for sym in SYMBOLS:
            key = (sym, period[0])
            grid[key] = run_one(sym, period, fetcher, base_cfg)

    # 汇总: 每个 mode 9格平均
    print("\n" + "=" * 70, flush=True)
    print(f"{'mode':>14}  {'avg_net':>8}  {'avg_sharpe':>10}  {'pos/9':>6}  {'avg_n':>6}", flush=True)
    print("-" * 70, flush=True)
    summary = {}
    for mode in EXIT_MODES:
        nets, sharpes, ns, pos = [], [], [], 0
        for key, m in grid.items():
            if mode in m and m[mode]:
                nets.append(m[mode]["net_pct"])
                sharpes.append(m[mode]["sharpe"])
                ns.append(m[mode]["n_trades"])
                if m[mode]["net_pct"] > 0:
                    pos += 1
        avg_net = float(np.mean(nets)) if nets else 0.0
        avg_sharpe = float(np.mean(sharpes)) if sharpes else 0.0
        avg_n = float(np.mean(ns)) if ns else 0.0
        summary[mode] = {"avg_net": avg_net, "avg_sharpe": avg_sharpe, "pos": pos, "avg_n": avg_n}
        print(f"{mode:>14}  {avg_net:7.2f}%  {avg_sharpe:10.2f}  {pos:>4}/9  {avg_n:6.1f}", flush=True)
    print("=" * 70, flush=True)

    # 输出 9格明细
    print("\n9格明细:", flush=True)
    print(f"{'symbol':<10} {'period':<8} " + " ".join(f"{m:>14}" for m in EXIT_MODES), flush=True)
    for sym in SYMBOLS:
        for period in PERIODS:
            key = (sym, period[0])
            cells = []
            for mode in EXIT_MODES:
                m = grid[key].get(mode, {})
                if m:
                    cells.append(f"{m['net_pct']:6.2f}%/sh{m['sharpe']:.2f}")
                else:
                    cells.append("       n/a    ")
            print(f"{sym:<10} {period[0]:<8} " + " ".join(f"{c:>14}" for c in cells), flush=True)

    return summary, grid


if __name__ == "__main__":
    main()
