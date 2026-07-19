"""Full walk-forward validation for K-line Kinetic Theory.

9-grid: 3 assets (BTC/ETH/SOL) x 3 periods (2024H1/2024H2/2025H1)
Each cell:
    sample-in  = 6 months before period  -> calibrate_thresholds
    sample-out = the period itself       -> generate signals + backtest
Compare exit modes: atr_spec / kinetic_trail / true_kinetic_floor
"""

import os
import sys
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from kmt.config import build_components
from kmt.data import DataFetcher
from kmt.signals import generate_signals
from kmt.backtest import run_backtest
from kmt.indicators import calibrate_thresholds

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
PERIODS = [
    ("2024H1", "2024-01-01", "2024-06-30", "2023-07-01", "2023-12-31"),
    ("2024H2", "2024-07-01", "2024-12-31", "2024-01-01", "2024-06-30"),
    ("2025H1", "2025-01-01", "2025-06-30", "2024-07-01", "2024-12-31"),
]
EXIT_MODES = ["atr_spec", "kinetic_trail", "true_kinetic_floor"]

CACHE_DIR = Path(__file__).parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)


def fetch_and_cache(symbol: str, interval: str, start: str, end: str, fetcher: DataFetcher):
    key = f"{symbol}_{interval}_{start}_{end}.pkl"
    path = CACHE_DIR / key
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    df = fetcher.fetch_range(symbol, interval, start, end)
    with open(path, "wb") as f:
        pickle.dump(df, f)
    return df


def fetch_all_data(fetcher: DataFetcher):
    """拉取所有需要的 4h + 1d 数据(2023-07-01 到 2025-06-30)。"""
    data = {}
    overall_start = "2023-07-01"
    overall_end = "2025-06-30"
    for sym in SYMBOLS:
        data[sym] = {}
        for iv in ["4h", "1d"]:
            print(f"  fetching {sym} {iv} {overall_start} ~ {overall_end} ...", flush=True)
            df = fetch_and_cache(sym, iv, overall_start, overall_end, fetcher)
            data[sym][iv] = df
            print(f"    rows={len(df)}", flush=True)
    return data


def run_one_cell(sym: str, period_name: str, out_start: str, out_end: str,
                 in_start: str, in_end: str, all_data: dict, comp):
    """跑一个 cell: 返回 {exit_mode: BacktestResult}。"""
    main_all = all_data[sym]["4h"]
    tf1d_all = all_data[sym]["1d"]

    out_start_ts = pd.Timestamp(out_start, tz="UTC")
    out_end_ts = pd.Timestamp(out_end, tz="UTC") + pd.Timedelta(days=1)  # 包含 end 当天
    in_start_ts = pd.Timestamp(in_start, tz="UTC")
    in_end_ts = pd.Timestamp(in_end, tz="UTC") + pd.Timedelta(days=1)

    # 样本内: 标定
    sample_in = main_all.loc[(main_all.index >= in_start_ts) & (main_all.index < in_end_ts)]
    if len(sample_in) < 100:
        return None
    sig_in = generate_signals(sample_in, {"1d": tf1d_all}, comp)
    kcfg_cal = calibrate_thresholds(sig_in, comp.kinetic)

    # 样本外: 测试
    sample_out = main_all.loc[(main_all.index >= out_start_ts) & (main_all.index < out_end_ts)]
    if len(sample_out) < 50:
        return None
    sig_out = generate_signals(sample_out, {"1d": tf1d_all}, comp, calibrate_cfg=kcfg_cal)

    results = {}
    for em in EXIT_MODES:
        res = run_backtest(sig_out, comp, exit_mode=em)
        results[em] = res
    return results, kcfg_cal, sig_out


def main():
    with open(Path(__file__).parent / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    comp = build_components(cfg)

    fetcher = DataFetcher()
    print("=== Fetching data ===", flush=True)
    all_data = fetch_all_data(fetcher)

    print("\n=== Running 9-grid walk-forward ===", flush=True)
    rows = []
    for sym in SYMBOLS:
        for pname, o_start, o_end, i_start, i_end in PERIODS:
            t0 = time.time()
            ret = run_one_cell(sym, pname, o_start, o_end, i_start, i_end, all_data, comp)
            if ret is None:
                print(f"  {sym} {pname}: SKIP (insufficient data)", flush=True)
                continue
            results, kcfg_cal, sig_out = ret
            n_long = int((sig_out["signal"] == 1).sum())
            n_short = int((sig_out["signal"] == -1).sum())
            for em, res in results.items():
                rows.append({
                    "symbol": sym,
                    "period": pname,
                    "exit_mode": em,
                    "net_pct": round(res.net_return, 2),
                    "sharpe": round(res.sharpe, 2),
                    "trades": res.n_trades,
                    "win_rate": round(res.win_rate, 1),
                    "max_dd": round(res.max_drawdown, 2),
                    "long_sig": n_long,
                    "short_sig": n_short,
                    "pd_thr": round(kcfg_cal.price_dev_threshold, 4),
                    "dz_pct": round(kcfg_cal.dif_zero_min_pct, 5),
                })
                print(f"  {sym} {pname} {em:20s}: net {res.net_return:6.2f}% sharpe {res.sharpe:5.2f} "
                      f"trades {res.n_trades:3d} win {res.win_rate:4.1f}% dd {res.max_drawdown:6.2f}% "
                      f"({n_long}L/{n_short}S) [{time.time()-t0:.1f}s]", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(Path(__file__).parent / "full_validate_results.csv", index=False)

    print("\n=== 9-grid Summary (per exit mode) ===", flush=True)
    for em in EXIT_MODES:
        sub = df[df["exit_mode"] == em]
        if len(sub) == 0:
            continue
        avg_net = sub["net_pct"].mean()
        avg_sharpe = sub["sharpe"].mean()
        n_pos = (sub["net_pct"] > 0).sum()
        print(f"  {em:20s}: avg_net {avg_net:6.2f}% avg_sharpe {avg_sharpe:5.2f} "
              f"pos {n_pos}/{len(sub)} avg_trades {sub['trades'].mean():.1f}", flush=True)

    print("\n=== Per-cell detail ===", flush=True)
    pivot = df.pivot_table(index=["symbol", "period"], columns="exit_mode", values="net_pct")
    print(pivot.to_string(), flush=True)
    pivot_s = df.pivot_table(index=["symbol", "period"], columns="exit_mode", values="sharpe")
    print("\n(sharpe)", flush=True)
    print(pivot_s.to_string(), flush=True)

    print(f"\nBaseline ref: kinetic_trail 9格 平均净4.22% sharpe0.48 6/9正", flush=True)
    print(f"Target: net>=10% AND sharpe>=1.0", flush=True)


if __name__ == "__main__":
    main()
