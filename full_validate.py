"""Walk-forward validation: 3 symbols (BTC/ETH/SOL) × 3 OOS periods × 3 exit modes.

For each (symbol, OOS period):
  1. in-sample = 6 months immediately before OOS
  2. calibrate_thresholds on in-sample (price_dev_threshold at 25th pct)
  3. apply calibrated cfg to OOS data, generate signals, run backtest

Exit modes compared:
  - atr_spec      : fixed 1.5*ATR stop + 3*ATR TP
  - kinetic_trail : EMA52-based trailing floor, no TP (current baseline)
  - kinetic_3bar  : Song's true '3号K线' low[i-3]/high[i-3] trailing floor, no TP

Baseline reference (from spec): kinetic_trail 9格 平均净+4.22% sharpe0.48 6/9正.

Hard constraints enforced:
  - anti-lookahead: pending signal fills at next bar open; concordance uses
    close_time searchsorted alignment.
  - realistic cost: apply_cost round-trip ≈ 0.31%.
  - walk-forward: in-sample calibration, OOS evaluation (no full-sample cal).
"""

import os
import sys
import time
import numpy as np
import pandas as pd

from kmt.config import load_config, build_components
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest
from kmt.data import DataFetcher, resample_to_higher_tf


CONFIG_PATH = "/workspace/config.yaml"
CACHE_DIR = "/workspace/data"
os.makedirs(CACHE_DIR, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SYMBOL_ALIAS = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL"}
MAIN_INTERVAL = "4h"
HIGHER_INTERVAL = "1d"

# Total data range (with 1 month warmup buffer before earliest in-sample)
DATA_START_MS = int(pd.Timestamp("2023-06-01", tz="UTC").value // 10**6)
DATA_END_MS = int(pd.Timestamp("2025-07-01", tz="UTC").value // 10**6)

# (name, oos_start, oos_end, is_start, is_end) — in-sample is 6 months BEFORE OOS
PERIODS = [
    ("2024H1", "2024-01-01", "2024-07-01", "2023-07-01", "2024-01-01"),
    ("2024H2", "2024-07-01", "2025-01-01", "2024-01-01", "2024-07-01"),
    ("2025H1", "2025-01-01", "2025-07-01", "2024-07-01", "2025-01-01"),
]

EXIT_MODES = ["atr_spec", "kinetic_trail", "asymmetry"]  # Round 14 asymmetry_long 证伪, 回滚
SIGNAL_COLS = ["signal_lenient"]  # Round 12 signal_hist_slope 证伪, 回滚

# 30-day warmup buffer for indicator computation
WARMUP_BUFFER_MS = 30 * 86400 * 1000


def ts(s):
    return int(pd.Timestamp(s, tz="UTC").value // 10**6)


def fetch_and_cache(symbol: str) -> pd.DataFrame:
    cache_path = os.path.join(CACHE_DIR, f"{symbol}_{MAIN_INTERVAL}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        if len(df) > 0 and df["open_time"].max() >= DATA_END_MS - 86400000:
            return df
    fetcher = DataFetcher()
    print(f"  fetching {symbol} {MAIN_INTERVAL} from Binance...")
    df = fetcher.fetch_klines(symbol, MAIN_INTERVAL, DATA_START_MS, DATA_END_MS)
    if len(df) == 0:
        raise RuntimeError(f"no data fetched for {symbol}")
    df.to_csv(cache_path, index=False)
    return df


def run_cell(df_full: pd.DataFrame, kc_base, rc, period: tuple, exit_mode: str, signal_col: str = "signal_lenient") -> dict:
    """Run one (symbol, period, exit_mode, signal_col) cell."""
    name, oos_start, oos_end, is_start, is_end = period
    oos_start_ms = ts(oos_start)
    oos_end_ms = ts(oos_end)
    is_start_ms = ts(is_start)
    is_end_ms = ts(is_end)

    # in-sample slice with warmup buffer
    is_df = df_full[
        (df_full["open_time"] >= is_start_ms - WARMUP_BUFFER_MS)
        & (df_full["open_time"] < is_end_ms)
    ].reset_index(drop=True)

    # OOS slice with warmup buffer (indicators need history before OOS start)
    oos_df = df_full[
        (df_full["open_time"] >= oos_start_ms - WARMUP_BUFFER_MS)
        & (df_full["open_time"] < oos_end_ms)
    ].reset_index(drop=True)

    if len(is_df) < 200 or len(oos_df) < 200:
        return {"n_trades": 0, "total_return": 0.0, "sharpe": 0.0, "max_dd": 0.0, "win_rate": 0.0, "err": "insufficient data"}

    # calibrate on in-sample (anti-lookahead: only in-sample data used)
    try:
        kc_cal, info = calibrate_thresholds(is_df, kc_base)
    except Exception as e:
        return {"n_trades": 0, "total_return": 0.0, "sharpe": 0.0, "max_dd": 0.0, "win_rate": 0.0, "err": f"calibrate failed: {e}"}

    # compute indicators + signals on OOS (with warmup)
    oos_ind = compute_all(oos_df, kc_cal)
    ht_df = resample_to_higher_tf(oos_df, HIGHER_INTERVAL)
    oos_sig = generate_signals(oos_df, oos_ind, kc_cal, higher_tf_dfs={HIGHER_INTERVAL: ht_df})

    # filter to actual OOS range (drop warmup)
    mask = (oos_df["open_time"] >= oos_start_ms) & (oos_df["open_time"] < oos_end_ms)
    oos_df_range = oos_df[mask].reset_index(drop=True)
    oos_ind_range = oos_ind[mask].reset_index(drop=True)
    oos_sig_range = oos_sig[mask].reset_index(drop=True)

    res = backtest(
        oos_df_range, oos_sig_range, oos_ind_range, rc,
        exit_mode=exit_mode,
        signal_col=signal_col,
    )
    return {
        "n_trades": res["n_trades"],
        "total_return": res["total_return"],
        "sharpe": res["sharpe"],
        "max_dd": res["max_dd"],
        "win_rate": res["win_rate"],
        "calibrated_threshold": info["price_dev_threshold"],
    }


def main():
    cfg_dict = load_config(CONFIG_PATH)
    kc_base, rc = build_components(cfg_dict)

    # fetch all symbols
    data = {}
    for sym in SYMBOLS:
        df = fetch_and_cache(sym)
        data[sym] = df
        print(
            f"  {sym}: {len(df)} bars "
            f"({pd.to_datetime(df['open_time'].min(), unit='ms')} "
            f"-> {pd.to_datetime(df['open_time'].max(), unit='ms')})"
        )

    rows = []
    for period in PERIODS:
        for sym in SYMBOLS:
            for signal_col in SIGNAL_COLS:
                for exit_mode in EXIT_MODES:
                    t0 = time.time()
                    r = run_cell(data[sym], kc_base, rc, period, exit_mode, signal_col=signal_col)
                    r["period"] = period[0]
                    r["symbol"] = SYMBOL_ALIAS[sym]
                    r["exit_mode"] = exit_mode
                    r["signal_col"] = signal_col
                    r["elapsed_s"] = round(time.time() - t0, 2)
                    rows.append(r)
                    print(
                        f"  [{period[0]} {SYMBOL_ALIAS[sym]:3s} {signal_col:14s} {exit_mode:14s}] "
                        f"trades={r['n_trades']:3d} ret={r['total_return']*100:+7.3f}% "
                        f"sharpe={r['sharpe']:+6.3f} dd={r['max_dd']*100:+7.2f}% "
                        f"({r['elapsed_s']:.1f}s)"
                    )

    df_res = pd.DataFrame(rows)
    df_res.to_csv("/workspace/walk_forward_results.csv", index=False)

    print("\n" + "=" * 110)
    print("PER-CELL RESULTS")
    print("=" * 110)
    print(df_res[["period", "symbol", "signal_col", "exit_mode", "n_trades", "total_return", "sharpe", "max_dd", "win_rate"]].to_string(index=False))

    print("\n" + "=" * 110)
    print("AGGREGATE BY (signal_col, exit_mode) — 9 cells each")
    print("=" * 110)
    agg = df_res.groupby(["signal_col", "exit_mode"]).agg(
        avg_return_pct=("total_return", lambda x: x.mean() * 100),
        avg_sharpe=("sharpe", "mean"),
        positive_cells=("total_return", lambda x: int((x > 0).sum())),
        avg_n_trades=("n_trades", "mean"),
        avg_max_dd_pct=("max_dd", lambda x: x.mean() * 100),
        avg_win_rate=("win_rate", "mean"),
    ).reset_index()
    print(agg.to_string(index=False))

    print("\n" + "=" * 110)
    print("BASELINE REFERENCE:")
    print("  spec 基线: kinetic_trail + lenient 9格 平均净+4.22% sharpe0.48 6/9正")
    print("  Round 7 新基线 (H7 asymmetry): asymmetry + lenient 9格 平均净+4.654% sharpe0.285 6/9正")
    print("=" * 110)

    # 当前基线 = asymmetry + lenient (Round 7 H7 后的最佳组合)
    base = agg[(agg["signal_col"] == "signal_lenient") & (agg["exit_mode"] == "asymmetry")]
    if len(base) == 0:
        print("ERROR: baseline (signal_lenient, asymmetry) not found in results")
        return
    base_row = base.iloc[0]
    print(f"\ncurrent baseline (lenient + asymmetry): avg_ret={base_row['avg_return_pct']:+.3f}%  sharpe={base_row['avg_sharpe']:.3f}  positive={base_row['positive_cells']}/9")
    for _, row in agg.iterrows():
        if row["signal_col"] == "signal_lenient" and row["exit_mode"] == "asymmetry":
            continue
        beats_baseline = (row["avg_return_pct"] > base_row["avg_return_pct"]) and (row["avg_sharpe"] > base_row["avg_sharpe"])
        # spec 绝对阈值: 净>4.22% 且 sharpe>0.48
        meets_spec = (row["avg_return_pct"] >= 4.22) and (row["avg_sharpe"] >= 0.48)
        # 最终达标: 净≥10% 且 sharpe≥1.0
        meets_target = (row["avg_return_pct"] >= 10.0) and (row["avg_sharpe"] >= 1.0)
        tag = f"{row['signal_col']}/{row['exit_mode']}"
        print(f"{tag:38s}: ret={row['avg_return_pct']:+7.3f}%  sharpe={row['avg_sharpe']:+6.3f}  pos={row['positive_cells']}/9  beats_base={beats_baseline}  meets_spec={meets_spec}  meets_target={meets_target}")
        if meets_target:
            print(f"  -> 已达标转监控 (>= 10% AND >= 1.0)")
        elif beats_baseline and meets_spec:
            print(f"  -> DECISION: KEEP {tag} as new baseline (>= spec 4.22% AND >= 0.48)")
        elif beats_baseline:
            print(f"  -> DECISION: relative improvement (beats current baseline)")


if __name__ == "__main__":
    main()
