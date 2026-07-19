"""宋健毅K线动能理论 - Full Walk-Forward Validation

3 symbols (BTC/ETH/SOL) x 3 out-of-sample periods (2024H1, 2024H2, 2025H1) = 9 cells.

For each cell:
  1. In-sample (6 months prior) -> calibrate_thresholds
  2. OOS (6 months) -> generate_signals + backtest
  3. Compare 3 exit modes:
       - atr_spec           (baseline 1: 1.5*ATR stop + 3*ATR TP, shorts no TP)
       - kinetic_trail      (baseline 2: EMA52-0.5*ATR trailing stop, no TP) <- CURRENT BEST
       - kt+dif_filter      (NEW HYPOTHESIS: kinetic_trail + DIF sign regime filter on entries)
                            longs require DIF > 0; shorts require DIF < 0
                            (Chinese theory: above-zero golden cross = 62% win,
                             below-zero = 31% win / 90% traps)

Anti-look-ahead:
  * signal at bar i close -> entry at bar i+1 open (pending_signal in backtest.py)
  * higher-TF concordance aligned by close_time searchsorted (only closed 1d bars)
  * in-sample calibration -> OOS test only
  * 30-day buffer before OOS for indicator warmup (no PnL counted from buffer)
  * apply_cost round-trip ~ 0.31%
"""
import sys
import os
import json
import argparse
import time
from datetime import datetime
sys.path.insert(0, "/workspace")

import numpy as np
import pandas as pd

from kmt.indicators import KineticConfig, compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest, compute_sharpe
from kmt.risk import RiskConfig
from kmt.data import DataFetcher


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SYMBOL_LABELS = ["BTC", "ETH", "SOL"]

# Walk-forward cells: (in_sample_start, in_sample_end, oos_start, oos_end, label)
PERIODS = [
    ("2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30", "2024H1"),
    ("2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31", "2024H2"),
    ("2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30", "2025H1"),
]

# Data range covers all in-sample + out-of-sample (with extra month for buffer)
DATA_START = "2023-06-01"
DATA_END = "2025-07-01"

INITIAL_CAPITAL = 100000.0
BUFFER_DAYS = 30  # indicator warmup before OOS

BASELINE_REF = {"avg_net": 4.22, "avg_sharpe": 0.48, "positive": 6, "n_cells": 9}


def slice_period(df, start, end):
    """Slice df to [start, end] based on open_time."""
    mask = (df["open_time"] >= pd.Timestamp(start, tz="UTC")) & \
           (df["open_time"] <= pd.Timestamp(end, tz="UTC"))
    return df.loc[mask].reset_index(drop=True)


def run_one_cell(df_4h_full, df_1d_full, in_s, in_e, oos_s, oos_e, exit_modes, verbose=False):
    """One walk-forward cell: calibrate on in-sample, test on OOS for all exit modes."""
    # ---- Step 1: in-sample calibration (baseline cfg just to get price_dev/dif_norm) ----
    df_4h_in = slice_period(df_4h_full, in_s, in_e)
    df_1d_in = slice_period(df_1d_full, in_s, in_e)
    kc_base = KineticConfig()
    df_in_ind = compute_all(df_4h_in, df_1d_in, kc_base)

    kc_calibrated = calibrate_thresholds(df_in_ind, KineticConfig())
    if verbose:
        print(f"      calibrated: price_dev_thr={kc_calibrated.price_dev_threshold:.4f}  "
              f"dif_zero_min_pct={kc_calibrated.dif_zero_min_pct:.5f}")

    # ---- Step 2: OOS data with 30-day buffer for indicator warmup ----
    buffer_start = (pd.Timestamp(oos_s, tz="UTC") - pd.Timedelta(days=BUFFER_DAYS)).strftime("%Y-%m-%d")
    df_4h_buf_oos = slice_period(df_4h_full, buffer_start, oos_e)
    df_1d_buf_oos = slice_period(df_1d_full, buffer_start, oos_e)

    oos_start_ts = pd.Timestamp(oos_s, tz="UTC")
    oos_days = (pd.Timestamp(oos_e, tz="UTC") - oos_start_ts).days

    results = {}
    for mode_name, (exit_mode, signal_filter) in exit_modes.items():
        # Generate signals on (buffer + OOS) with calibrated cfg
        sig_full = generate_signals(df_4h_buf_oos, df_1d_buf_oos, kc_calibrated, mode="lenient")

        # Apply post-hoc signal filter if specified
        if signal_filter == "dif_sign":
            dif_sign = np.sign(sig_full["dif"].values)
            long_mask = (sig_full["signal_lenient"].values == 1) & (dif_sign > 0)
            short_mask = (sig_full["signal_lenient"].values == -1) & (dif_sign < 0)
            new_sig = np.where(long_mask, 1, np.where(short_mask, -1, 0))
            sig_full["signal"] = new_sig

        # Run backtest on full (buffer + OOS) range to preserve signal continuity
        rc = RiskConfig()
        res = backtest(sig_full, risk_cfg=rc, exit_mode=exit_mode,
                       initial_capital=INITIAL_CAPITAL)

        # Filter trades to those with entry_time in OOS (drop buffer-period trades)
        oos_trades = []
        for t in res["trades"]:
            et = t["entry_time"]
            if isinstance(et, (int, np.integer)):
                # entry_time was set as entry_idx if open_time missing -- shouldn't happen
                continue
            et_ts = pd.Timestamp(et)
            if et_ts >= oos_start_ts:
                oos_trades.append(t)

        # Compound OOS trades only (start fresh from INITIAL_CAPITAL at OOS start)
        equity = INITIAL_CAPITAL
        for t in oos_trades:
            equity *= (1.0 + t["pnl_pct"])
        return_pct = (equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100.0
        sharpe = compute_sharpe(oos_trades, oos_days)

        results[mode_name] = {
            "return_pct": float(return_pct),
            "sharpe": float(sharpe),
            "n_trades": len(oos_trades),
            "n_long": int(sum(1 for t in oos_trades if t["side"] == 1)),
            "n_short": int(sum(1 for t in oos_trades if t["side"] == -1)),
            "final_equity": float(equity),
            "calibrated_price_dev_thr": float(kc_calibrated.price_dev_threshold),
            "calibrated_dif_zero_min_pct": float(kc_calibrated.dif_zero_min_pct),
        }
    return results


def fetch_all_data(fetcher, symbols, use_cache=True):
    data = {}
    for sym in symbols:
        print(f"  Fetching {sym} 4h...", end=" ", flush=True)
        t0 = time.time()
        df_4h = fetcher.fetch_range(sym, "4h", DATA_START, DATA_END, use_cache=use_cache)
        print(f"{len(df_4h)} bars ({time.time()-t0:.1f}s)", flush=True)
        print(f"  Fetching {sym} 1d...", end=" ", flush=True)
        t0 = time.time()
        df_1d = fetcher.fetch_range(sym, "1d", DATA_START, DATA_END, use_cache=use_cache)
        print(f"{len(df_1d)} bars ({time.time()-t0:.1f}s)", flush=True)
        data[sym] = {"4h": df_4h, "1d": df_1d}
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true", help="Skip data cache, force re-fetch")
    args = parser.parse_args()

    print("=" * 110)
    print("宋健毅K线动能理论 - Full Walk-Forward Validation (3 symbols x 3 periods = 9 cells)")
    print("=" * 110)
    print(f"Baseline reference: kinetic_trail 9格 avg_net={BASELINE_REF['avg_net']}% "
          f"sharpe={BASELINE_REF['avg_sharpe']} positive={BASELINE_REF['positive']}/9")
    print()

    # Exit modes to compare
    # NOTE: kt+dif_filter hypothesis was tested in Round 1 and FAILED
    #       (-2.41%/-4.92/3-9 vs kinetic_trail 5.70%/-0.61/4-9).
    #       Root cause: zero_axis pattern fires AT the moment DIF crosses zero,
    #       so requiring DIF sign to match side eliminates 88% of trades (128->40).
    #       It was logically self-contradictory and has been removed.
    exit_modes = {
        "atr_spec":           ("atr_spec", None),         # baseline 1
        "kinetic_trail":      ("kinetic_trail", None),    # baseline 2 (current best)
    }

    # ---- Step 1: Fetch data ----
    print("[1/3] Fetching data...")
    fetcher = DataFetcher()
    data = fetch_all_data(fetcher, SYMBOLS, use_cache=not args.no_cache)

    # ---- Step 2: Run walk-forward ----
    print("\n[2/3] Running walk-forward backtest...")
    all_results = {m: {} for m in exit_modes}
    for sym_idx, sym in enumerate(SYMBOLS):
        sym_label = SYMBOL_LABELS[sym_idx]
        df_4h = data[sym]["4h"]
        df_1d = data[sym]["1d"]
        for in_s, in_e, oos_s, oos_e, label in PERIODS:
            cell_key = f"{sym_label}_{label}"
            print(f"  {cell_key}: in-sample {in_s}..{in_e} -> OOS {oos_s}..{oos_e}")
            results = run_one_cell(df_4h, df_1d, in_s, in_e, oos_s, oos_e,
                                   exit_modes, verbose=True)
            for m, r in results.items():
                all_results[m][cell_key] = r
                print(f"      {m:>20}: net={r['return_pct']:>7.2f}%  sharpe={r['sharpe']:.2f}  "
                      f"trades={r['n_trades']:>3} (L{r['n_long']}/S{r['n_short']})")

    # ---- Step 3: Aggregate and print ----
    print("\n[3/3] Results Table")
    print("=" * 110)
    header = f"{'Cell':<14} |"
    for m in exit_modes:
        header += f" {m:>22} |"
    print(header)
    sub = f"{'':<14} |"
    for _ in exit_modes:
        sub += f" {'net%/sharpe/n(L/S)':>22} |"
    print(sub)
    print("-" * 110)

    cell_keys = list(all_results["kinetic_trail"].keys())
    for cell in cell_keys:
        row = f"{cell:<14} |"
        for m in exit_modes:
            r = all_results[m][cell]
            row += f" {r['return_pct']:>7.2f}%/{r['sharpe']:.2f}/{r['n_trades']:>2}(L{r['n_long']}/S{r['n_short']}) |"
        print(row)

    print("-" * 110)
    print("Aggregate (9 cells):")
    summary = {"baseline_ref": BASELINE_REF, "modes": {}, "cells": cell_keys,
               "periods": [{"in_s": p[0], "in_e": p[1], "oos_s": p[2], "oos_e": p[3], "label": p[4]} for p in PERIODS],
               "symbols": SYMBOL_LABELS}
    for m in exit_modes:
        returns = [all_results[m][c]["return_pct"] for c in cell_keys]
        sharpes = [all_results[m][c]["sharpe"] for c in cell_keys]
        avg_ret = float(np.mean(returns))
        avg_sharpe = float(np.mean(sharpes))
        n_pos = int(sum(1 for r in returns if r > 0))
        n_trades_total = int(sum(all_results[m][c]["n_trades"] for c in cell_keys))
        print(f"  {m:>20}: avg_net={avg_ret:>7.2f}%  avg_sharpe={avg_sharpe:.2f}  "
              f"positive={n_pos}/9  total_trades={n_trades_total}")
        summary["modes"][m] = {
            "avg_net": avg_ret,
            "avg_sharpe": avg_sharpe,
            "positive": n_pos,
            "total_trades": n_trades_total,
            "cells": {c: all_results[m][c] for c in cell_keys},
        }

    print()
    print(f"Baseline reference: kinetic_trail avg_net={BASELINE_REF['avg_net']}% "
          f"sharpe={BASELINE_REF['avg_sharpe']} positive={BASELINE_REF['positive']}/9")
    print("Decision rule: KEEP new hypothesis only if avg_net > 4.22% AND avg_sharpe > 0.48")

    # Save detailed results
    os.makedirs("/workspace/.cache", exist_ok=True)
    out_path = "/workspace/.cache/last_validation.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nDetailed results saved to {out_path}")


if __name__ == "__main__":
    main()
