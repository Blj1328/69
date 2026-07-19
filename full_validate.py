"""Walk-forward validation: 3 symbols x 3 periods x 3 exit modes.

In-sample (first 6 months of each period): calibrate_thresholds (price_dev 25th pct).
Out-of-sample (remaining months): test signals + exit modes.
Compare atr_spec / kinetic_trail (baseline) / kinetic_3k (hypothesis).

Baseline reference: kinetic_trail 9-grid avg net +4.22% sharpe 0.48 6/9 positive.
"""
import sys
import os
import time
import traceback

sys.path.insert(0, "/workspace")

import numpy as np
import pandas as pd

from kmt.config import build_components
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest
from kmt.data import DataFetcher


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# Each PERIOD is the OUT-OF-SAMPLE window. In-sample = previous 6 months (walk-forward).
PERIODS = [
    ("2024H1", "2024-01-01", "2024-06-30"),  # in-sample: 2023-07..2023-12
    ("2024H2", "2024-07-01", "2024-12-31"),  # in-sample: 2024-01..2024-06
    ("2025H1", "2025-01-01", "2025-06-30"),  # in-sample: 2024-07..2024-12
]
EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_3k"]

IN_SAMPLE_MONTHS = 6
WARMUP_DAYS = 90  # buffer for EMA52 / ADX / ATR warmup


def fetch_with_warmup(fetcher, symbol, start, end, interval):
    """Fetch from (start - 6 months - warmup) to end, so we have in-sample + OOS + warmup."""
    start_dt = pd.Timestamp(start, tz="UTC") - pd.DateOffset(months=IN_SAMPLE_MONTHS) - pd.Timedelta(days=WARMUP_DAYS)
    return fetcher.fetch(symbol, interval, start_dt.strftime("%Y-%m-%d"), end)


def split_in_out(df, start, end, in_months=IN_SAMPLE_MONTHS):
    """In-sample = [start - in_months, start); OOS = [start, end]."""
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    in_start = start_ts - pd.DateOffset(months=in_months)
    in_sample = df[(df.index >= in_start) & (df.index < start_ts)]
    out_sample = df[(df.index >= start_ts) & (df.index <= end_ts)]
    return in_sample, out_sample, start_ts


def compute_metrics(trades_df):
    if trades_df is None or trades_df.empty:
        return {"net": 0.0, "sharpe": 0.0, "n_trades": 0, "win_rate": 0.0, "positive": 0}
    rets = trades_df["ret_pct"].values
    net = float((1 + rets).prod() - 1)
    if len(rets) > 1 and float(rets.std()) > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(len(rets)))
    else:
        sharpe = 0.0
    win_rate = float((rets > 0).mean())
    return {
        "net": net * 100,
        "sharpe": sharpe,
        "n_trades": int(len(rets)),
        "win_rate": win_rate * 100,
        "positive": 1 if net > 0 else 0,
    }


def run_one(fetcher, symbol, period_name, start, end, base_cfg):
    """Fetch + process + run all exit modes for one (symbol, period) cell."""
    try:
        df_4h = fetch_with_warmup(fetcher, symbol, start, end, "4h")
        df_1d = fetch_with_warmup(fetcher, symbol, start, end, "1d")
    except Exception as e:
        print(f"  fetch failed: {e}")
        return []

    if df_4h.empty or len(df_4h) < 200:
        print(f"  insufficient 4h data: {len(df_4h)}")
        return []

    in_sample, out_sample, in_end = split_in_out(df_4h, start, end)
    if in_sample.empty or out_sample.empty:
        print(f"  empty split: in={len(in_sample)} out={len(out_sample)}")
        return []

    # in-sample: compute indicators, calibrate
    in_with_ind = compute_all(in_sample.copy(), base_cfg["kinetic"])
    cfg_cal, _ = calibrate_thresholds(in_with_ind, base_cfg["kinetic"])

    # full 4h + 1d with calibrated cfg
    df_full = compute_all(df_4h.copy(), cfg_cal)
    df_1d_ind = compute_all(df_1d.copy(), cfg_cal)
    df_full = generate_signals(df_full, cfg_cal, {"1d": df_1d_ind})

    # OOS slice (after in_end)
    oos = df_full[df_full.index >= in_end]
    oos = oos[oos.index <= pd.Timestamp(end, tz="UTC")]
    if oos.empty:
        print(f"  empty OOS")
        return []

    sig_count = int((oos["signal_lenient"] != 0).sum())
    long_count = int((oos["signal_lenient"] == 1).sum())
    short_count = int((oos["signal_lenient"] == -1).sum())
    print(f"  OOS bars={len(oos)} signals={sig_count} long={long_count} short={short_count}")

    results = []
    for exit_mode in EXIT_MODES:
        try:
            trades = backtest(oos, cfg_cal, base_cfg["risk"], exit_mode=exit_mode)
            m = compute_metrics(trades)
            m["symbol"] = symbol
            m["period"] = period_name
            m["exit_mode"] = exit_mode
            results.append(m)
            print(f"    {exit_mode}: net={m['net']:.2f}% sharpe={m['sharpe']:.2f} n={m['n_trades']} win={m['win_rate']:.1f}% pos={m['positive']}")
        except Exception as e:
            print(f"    {exit_mode}: ERROR {e}")
            traceback.print_exc()
    return results


def run_validation():
    print("=== Walk-forward validation ===")
    print(f"Symbols: {SYMBOLS}")
    print(f"Periods: {[p[0] for p in PERIODS]}")
    print(f"Exit modes: {EXIT_MODES}")
    print(f"In-sample months: {IN_SAMPLE_MONTHS}")
    print()

    cfg = build_components("/workspace/config.yaml")
    fetcher = DataFetcher()

    all_results = []
    for symbol in SYMBOLS:
        for period_name, start, end in PERIODS:
            print(f"\n=== {symbol} {period_name} ({start}..{end}) ===")
            cell_results = run_one(fetcher, symbol, period_name, start, end, cfg)
            all_results.extend(cell_results)

    print("\n\n=== SUMMARY ===")
    if not all_results:
        print("no results")
        return

    df_res = pd.DataFrame(all_results)
    print("\nPer-cell results:")
    print(df_res.pivot_table(
        index=["symbol", "period"],
        columns="exit_mode",
        values=["net", "sharpe"],
    ))

    print("\nAggregate by exit_mode:")
    for exit_mode in EXIT_MODES:
        sub = df_res[df_res["exit_mode"] == exit_mode]
        if sub.empty:
            continue
        avg_net = sub["net"].mean()
        avg_sharpe = sub["sharpe"].mean()
        pos = int(sub["positive"].sum())
        total_trades = int(sub["n_trades"].sum())
        print(
            f"  {exit_mode:14s}: avg_net={avg_net:6.2f}% avg_sharpe={avg_sharpe:5.2f} "
            f"positive={pos}/{len(sub)} total_trades={total_trades}"
        )

    print("\nBaseline reference: kinetic_trail 9-grid avg net +4.22% sharpe 0.48 6/9 positive")
    print("Goal: avg net >= 10% AND sharpe >= 1.0")

    # save results to CSV
    df_res.to_csv("/workspace/wf_results.csv", index=False)
    print("\nResults saved to /workspace/wf_results.csv")


if __name__ == "__main__":
    run_validation()
