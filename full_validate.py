"""full_validate.py - Walk-forward 验证脚本。

4h主周期 / lenient信号 / 3标的(BTC/ETH/SOL) × 3时段(2024H1/2024H2/2025H1)
每时段: 样本内前6月 calibrate_thresholds 标定 → 样本外测试
对比: atr_spec / kinetic_trail / kinetic_trail_spec(新假设)

基线参照: kinetic_trail 9格平均 净4.22% sharpe0.48 6/9正
"""
from __future__ import annotations

import sys
import time
import warnings
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from kmt.data import DataFetcher
from kmt.indicators import KineticConfig, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import run_backtest, BacktestConfig
from kmt.risk import RiskConfig

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

# (name, train_start, train_end, test_start, test_end) UTC ms
PERIODS = [
    ("2024H1", 1704067200000, 1717200000000, 1717200000000, 1725148800000),
    ("2024H2", 1711929600000, 1725148800000, 1725148800000, 1735689600000),
    ("2025H1", 1717200000000, 1733011200000, 1733011200000, 1746057600000),
]

EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_trail_spec"]


def fetch_all(fetcher: DataFetcher) -> Dict[str, Dict[str, pd.DataFrame]]:
    """抓取所有 标的 × 周期(4h/1d) 数据"""
    out = {}
    for sym in SYMBOLS:
        out[sym] = {}
        out[sym]["4h"] = fetcher.get(sym, "4h", 1704067200000, 1746057600000)
        out[sym]["1d"] = fetcher.get(sym, "1d", 1704067200000, 1746057600000)
        print(f"  fetched {sym}: 4h={len(out[sym]['4h'])} 1d={len(out[sym]['1d'])}")
    return out


def slice_period(df: pd.DataFrame, start_ms: int, end_ms: int) -> pd.DataFrame:
    return df[(df["open_time"] >= start_ms) & (df["open_time"] < end_ms)]


def run_one(df_4h: pd.DataFrame, df_1d: pd.DataFrame,
            train_start: int, train_end: int, test_start: int, test_end: int,
            exit_mode: str) -> Dict:
    """单标的单时段 walk-forward: 训练集标定 → 测试集跑回测"""
    # 1) 训练集标定
    train_df = slice_period(df_4h, train_start, train_end)
    if len(train_df) < 200:
        return {"net_return_pct": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0, "err": "train_too_short"}
    base_cfg = KineticConfig()
    cal_cfg = calibrate_thresholds(train_df, base_cfg)

    # 2) 测试集生成信号 + 回测
    test_df = slice_period(df_4h, test_start, test_end)
    test_1d = slice_period(df_1d, test_start - 86400000 * 30, test_end)  # 多取1月历史保证searchsorted不越界
    if len(test_df) < 50:
        return {"net_return_pct": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0, "err": "test_too_short"}

    # 测试集上需重新计算指标(用标定后的cfg)
    sig = generate_signals(test_df, cal_cfg, higher_tf_df=test_1d)
    bt = run_backtest(sig, BacktestConfig(exit_mode=exit_mode, risk=RiskConfig()))
    return {
        "net_return_pct": bt["net_return_pct"],
        "sharpe": bt["sharpe"],
        "n_trades": bt["n_trades"],
        "win_rate": bt["win_rate"],
    }


def main():
    print("=" * 80)
    print("KMT Walk-forward Validation: 4h / lenient / 3 symbols × 3 periods × 3 modes")
    print("=" * 80)

    fetcher = DataFetcher()
    print("[1/2] Fetching data...")
    data = fetch_all(fetcher)

    print("\n[2/2] Running walk-forward backtests...")
    # results[mode][sym][period] = dict
    results = {m: {s: {} for s in SYMBOLS} for m in EXIT_MODES}

    for mode in EXIT_MODES:
        print(f"\n--- exit_mode = {mode} ---")
        for sym in SYMBOLS:
            for pname, ts, te, vs, ve in PERIODS:
                t0 = time.time()
                r = run_one(data[sym]["4h"], data[sym]["1d"], ts, te, vs, ve, mode)
                results[mode][sym][pname] = r
                el = time.time() - t0
                print(f"  {sym:8s} {pname}: net={r['net_return_pct']:7.2f}%  sharpe={r['sharpe']:6.2f}  n={r['n_trades']:3d}  wr={r['win_rate']:.2f}  ({el:.1f}s)")

    # 汇总
    print("\n" + "=" * 80)
    print("SUMMARY (9-cell grid per mode: 3 symbols × 3 periods)")
    print("=" * 80)
    summary = {}
    for mode in EXIT_MODES:
        nets = []
        sharpes = []
        pos_cells = 0
        for sym in SYMBOLS:
            for pname, _, _, _, _ in PERIODS:
                r = results[mode][sym][pname]
                nets.append(r["net_return_pct"])
                sharpes.append(r["sharpe"])
                if r["net_return_pct"] > 0:
                    pos_cells += 1
        avg_net = float(np.mean(nets))
        avg_sharpe = float(np.mean(sharpes))
        summary[mode] = (avg_net, avg_sharpe, pos_cells, len(nets))
        print(f"  {mode:22s}: avg_net={avg_net:7.2f}%  avg_sharpe={avg_sharpe:6.2f}  pos={pos_cells}/{len(nets)}")

    # 对比基线
    print("\n" + "-" * 80)
    print("Baseline reference: kinetic_trail  avg_net=4.22%  avg_sharpe=0.48  pos=6/9")
    print("-" * 80)
    base_net, base_sh, base_pos, _ = summary.get("kinetic_trail", (0, 0, 0, 9))
    spec_net, spec_sh, spec_pos, _ = summary.get("kinetic_trail_spec", (0, 0, 0, 9))
    print(f"  kinetic_trail      (baseline)  : {base_net:7.2f}% / {base_sh:.2f} / {base_pos}/9")
    print(f"  kinetic_trail_spec (hypothesis): {spec_net:7.2f}% / {spec_sh:.2f} / {spec_pos}/9")
    delta_net = spec_net - base_net
    delta_sh = spec_sh - base_sh
    print(f"  delta                          : {delta_net:+.2f}% / {delta_sh:+.2f}")
    keep = (spec_net > base_net) and (spec_sh > base_sh)
    print(f"  decision: {'KEEP' if keep else 'ROLLBACK'} (need spec_net>base_net AND spec_sharpe>base_sharpe)")
    print(f"  target: net>=10% AND sharpe>=1.0  -> {'ACHIEVED' if (spec_net>=10 and spec_sh>=1.0) else 'NOT YET'}")

    return results, summary


if __name__ == "__main__":
    main()
