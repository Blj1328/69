"""Full 9-cell walk-forward validation.

Cells: 3 symbols (BTC/ETH/SOL) x 3 periods (2024H1/2024H2/2025H1)
For each cell:
  - Fetch 4h bars for the full period plus a 6-month in-sample prefix for calibration
  - Calibrate thresholds on in-sample (first 6 months of the period)
  - Test on the out-of-sample remainder (the H1/H2 half)
  - Compare exit modes: atr_spec, kinetic_trail (EMA-ATR baseline), kinetic_real (new spec)

Baseline reference: kinetic_trail 9-cell avg net +4.22% sharpe 0.48 6/9 positive.
"""
from __future__ import annotations

import sys
import time
import traceback
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")

from kmt.config import load_yaml
from kmt.data import DataFetcher
from kmt.indicators import _ema, calibrate_thresholds, compute_all
from kmt.signals import generate
from kmt.backtest import BacktestConfig, run
from kmt.risk import RiskConfig


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
PERIODS = [
    ("2024H1", "2024-01-01", "2024-07-01"),
    ("2024H2", "2024-07-01", "2025-01-01"),
    ("2025H1", "2025-01-01", "2025-07-01"),
]
EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_real"]

# In-sample calibration window: 6 months of 4h bars (~6*30*6=1080 bars)
CALIB_BARS = 6 * 30 * 6


def fetch_with_higher_tf(fetcher: DataFetcher, symbol: str, start: str, end: str):
    """Fetch 4h main + 1d higher TF, with 60 bars prefix for indicator warm-up."""
    # Add ~60 days prefix to let EMA52 / ATR14 warm up
    start_dt = pd.Timestamp(start, tz="UTC")
    prefix_dt = start_dt - pd.Timedelta(days=60)
    prefix_str = prefix_dt.strftime("%Y-%m-%d")
    df_4h = fetcher.fetch_range(symbol, "4h", prefix_str, end)
    df_1d = fetcher.fetch_range(symbol, "1d", prefix_str, end)
    if len(df_4h) < 100 or len(df_1d) < 50:
        raise RuntimeError(f"insufficient data for {symbol}: 4h={len(df_4h)} 1d={len(df_1d)}")
    df_1d["ema52"] = _ema(df_1d["close"], 52)
    # Mark which 4h bars are within the actual test period (>= start)
    df_4h["_in_test"] = df_4h["open_time"] >= start_dt
    return df_4h, df_1d


def run_cell(symbol: str, start: str, end: str, fetcher: DataFetcher, base_kinetic, base_risk: RiskConfig) -> Dict:
    df_4h, df_1d = fetch_with_higher_tf(fetcher, symbol, start, end)
    test_start_dt = pd.Timestamp(start, tz="UTC")

    # In-sample = first CALIB_BARS bars of the PREFIX-included series, but constrained to before test period
    is_end_idx = df_4h.index[df_4h["open_time"] < test_start_dt].max() + 1
    is_df = df_4h.iloc[:is_end_idx]
    if len(is_df) > CALIB_BARS:
        is_df = is_df.iloc[-CALIB_BARS:]
    calib_cfg = calibrate_thresholds(is_df, base_kinetic)

    # Compute features + signals on FULL series (prefix + test), using calibrated cfg
    higher = {"1d": df_1d}
    df_feat = compute_all(df_4h, calib_cfg, higher_tf_data=higher)
    df_sig = generate(df_feat, calib_cfg, higher_tf_data=higher)

    # Filter to test period
    df_test = df_sig[df_sig["open_time"] >= test_start_dt].reset_index(drop=True)
    if len(df_test) < 100:
        raise RuntimeError(f"test set too small: {len(df_test)}")

    results = {}
    for mode in EXIT_MODES:
        bt_cfg = BacktestConfig(exit_mode=mode)
        try:
            r = run(df_test, bt_cfg, base_risk)
            results[mode] = {
                "net_pct": r["net_pct"],
                "sharpe": r["sharpe"],
                "max_dd_pct": r["max_dd_pct"],
                "n_trades": r["n_trades"],
                "win_rate": r["win_rate"],
            }
        except Exception as e:
            results[mode] = {"error": str(e)}
    return results


def main():
    cfg = load_yaml("/workspace/config.yaml")
    fetcher = DataFetcher()

    # cells[symbol][period] = {mode: stats}
    cells: Dict[str, Dict[str, Dict]] = {s: {} for s in SYMBOLS}

    for symbol in SYMBOLS:
        for pname, pstart, pend in PERIODS:
            key = f"{symbol}_{pname}"
            print(f"\n=== {key} ===", flush=True)
            for attempt in range(3):
                try:
                    res = run_cell(symbol, pstart, pend, fetcher, cfg.kinetic, cfg.risk)
                    cells[symbol][pname] = res
                    for mode in EXIT_MODES:
                        if mode in res and "error" not in res[mode]:
                            r = res[mode]
                            print(f"  {mode:14s} net={r['net_pct']:+6.2f}% sharpe={r['sharpe']:+5.2f} "
                                  f"trades={r['n_trades']:3d} maxDD={r['max_dd_pct']:+6.2f}%", flush=True)
                        else:
                            print(f"  {mode:14s} ERROR: {res.get(mode, {}).get('error', 'unknown')}", flush=True)
                    break
                except Exception as e:
                    print(f"  attempt {attempt+1} failed: {e}", flush=True)
                    traceback.print_exc()
                    time.sleep(2)
            else:
                cells[symbol][pname] = {m: {"error": "all attempts failed"} for m in EXIT_MODES}

    # Aggregate by mode across 9 cells
    print("\n\n========== AGGREGATE ==========", flush=True)
    for mode in EXIT_MODES:
        nets, sharpes, pos = [], [], 0
        for symbol in SYMBOLS:
            for pname, _, _ in PERIODS:
                r = cells.get(symbol, {}).get(pname, {}).get(mode, {})
                if "error" in r:
                    continue
                nets.append(r["net_pct"])
                sharpes.append(r["sharpe"])
                if r["net_pct"] > 0:
                    pos += 1
        n = len(nets)
        if n == 0:
            print(f"{mode}: no valid cells", flush=True)
            continue
        avg_net = float(np.mean(nets))
        avg_sharpe = float(np.mean(sharpes))
        print(f"{mode:14s} cells={n} avg_net={avg_net:+6.2f}% avg_sharpe={avg_sharpe:+5.2f} positive={pos}/{n}",
              flush=True)

    # Save summary to JSON for inspection
    import json
    with open("/workspace/full_validate_results.json", "w") as f:
        json.dump(cells, f, indent=2, default=str)
    print("\nResults saved to /workspace/full_validate_results.json", flush=True)


if __name__ == "__main__":
    main()
