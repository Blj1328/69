"""Walk-forward validation: 3 symbols x 3 periods x {atr_spec, kinetic_trail, hypothesis}.

Walk-forward structure:
    Period 2024H1: calibrate on 2023H2 (Jul-Dec 2023), test on Jan-Jun 2024
    Period 2024H2: calibrate on 2024H1, test on Jul-Dec 2024
    Period 2025H1: calibrate on 2024H2, test on Jan-Jun 2025

For each (symbol, period) cell = 1 OOS result. 3 symbols x 3 periods = 9 cells per exit_mode.

Baseline reference: kinetic_trail 9-cell avg net +4.22%, sharpe 0.48, 6/9 positive.

Usage:
    python full_validate.py
    python full_validate.py --no-cache        # ignore cached data
    python full_validate.py --exit-modes kinetic_trail atr_spec
"""
import argparse
import os
import sys
import json
import copy
import time
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, "/workspace")

from kmt.config import build_components
from kmt.indicators import compute_all, calibrate_thresholds, KineticConfig
from kmt.signals import generate_signals, _concordance_aligned
from kmt.backtest import backtest, sharpe, sharpe_from_equity, EXIT_MODES
from kmt.data import DataFetcher

CONFIG_PATH = "/workspace/config.yaml"
CACHE_DIR = "/workspace/.cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# (label, cal_start, cal_end, test_start, test_end) all ISO date strings
PERIODS = [
    ("2024H1", "2023-07-01", "2024-01-01", "2024-01-01", "2024-07-01"),
    ("2024H2", "2024-01-01", "2024-07-01", "2024-07-01", "2025-01-01"),
    ("2025H1", "2024-07-01", "2025-01-01", "2025-01-01", "2025-07-01"),
]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# Baseline modes + hypothesis mode "kinetic_song"
EXH_MODES = ["atr_spec", "kinetic_trail", "kinetic_song"]


def iso_to_ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def fetch_with_cache(fetcher: DataFetcher, symbol: str, interval: str,
                     start_ms: int, end_ms: int, use_cache: bool = True) -> pd.DataFrame:
    cache_key = f"{symbol}_{interval}_{start_ms}_{end_ms}.parquet"
    cache_path = os.path.join(CACHE_DIR, cache_key)
    if use_cache and os.path.exists(cache_path):
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass
    df = fetcher.fetch_klines(symbol, interval, start_ms, end_ms)
    if not df.empty:
        try:
            df.to_parquet(cache_path, index=False)
        except Exception:
            pass
    return df


def run_one_cell(fetcher: DataFetcher, symbol: str, period: tuple,
                 kinetic_base: KineticConfig, risk_cfg, exit_modes: list,
                 use_cache: bool = True, hypothesis_fn=None) -> dict:
    label, cal_start, cal_end, test_start, test_end = period
    # Fetch data covering both cal and test periods (12 months total)
    full_start = iso_to_ms(cal_start)
    full_end = iso_to_ms(test_end)
    df4 = fetch_with_cache(fetcher, symbol, "4h", full_start, full_end, use_cache)
    df1d = fetch_with_cache(fetcher, symbol, "1d", full_start, full_end, use_cache)
    if df4.empty or df1d.empty:
        return {"error": f"no data for {symbol} {label}"}

    cal_start_ms = iso_to_ms(cal_start)
    cal_end_ms = iso_to_ms(cal_end)
    test_start_ms = iso_to_ms(test_start)
    test_end_ms = iso_to_ms(test_end)

    # Calibration period: in-sample 4h data, fit thresholds
    mask_cal = (df4["open_time"] >= pd.Timestamp(cal_start, tz="UTC")) & \
               (df4["open_time"] < pd.Timestamp(cal_end, tz="UTC"))
    df_cal = df4[mask_cal].copy()
    if len(df_cal) < 100:
        return {"error": f"insufficient cal data for {symbol} {label}: {len(df_cal)}"}

    k_cal = calibrate_thresholds(df_cal, copy.deepcopy(kinetic_base))

    # Test period: out-of-sample 4h data
    mask_test = (df4["open_time"] >= pd.Timestamp(test_start, tz="UTC")) & \
                (df4["open_time"] < pd.Timestamp(test_end, tz="UTC"))
    df_test = df4[mask_test].copy().reset_index(drop=True)
    if len(df_test) < 50:
        return {"error": f"insufficient test data for {symbol} {label}: {len(df_test)}"}

    # Compute 1d indicators on full 1d history (alignment handles lookahead)
    df1d_ind = compute_all(df1d, k_cal)
    htfs = [("1d", df1d_ind)]
    cl, cs = _concordance_aligned(df_test, htfs, k_cal)

    # Compute 4h indicators on test period with concordance
    df_test_ind = compute_all(df_test, k_cal, cl, cs)
    df_test_sig = generate_signals(df_test_ind, k_cal, cl, cs)

    results = {}
    for mode in exit_modes:
        if mode == "hypothesis" and hypothesis_fn is not None:
            res = hypothesis_fn(df_test_sig, k_cal, risk_cfg)
        else:
            res = backtest(df_test_sig, k_cal, risk_cfg,
                           exit_mode=mode, signal_col="signal_lenient")
        s_bar = sharpe(res["returns_series"]) if res["returns_series"] is not None else 0.0
        s_eq = sharpe_from_equity(res.get("equity_curve"))
        results[mode] = {
            "net": res["net_return"],
            "sharpe_bar": s_bar,
            "sharpe": s_eq,  # daily equity-curve Sharpe (primary)
            "trades": res["n_trades"],
            "win_rate": float((res["trades"]["return"] > 0).mean() * 100) if res["n_trades"] > 0 else 0.0,
        }
    return results


def aggregate(results: dict, exit_modes: list) -> dict:
    agg = {}
    for mode in exit_modes:
        nets, sharpes, pos = [], [], 0
        for sym in SYMBOLS:
            for per in PERIODS:
                key = (sym, per[0])
                if key in results and mode in results[key] and "error" not in results[key]:
                    cell = results[key][mode]
                    nets.append(cell["net"])
                    sharpes.append(cell["sharpe"])
                    if cell["net"] > 0:
                        pos += 1
        n = len(nets)
        agg[mode] = {
            "avg_net": float(np.mean(nets)) if n else 0.0,
            "avg_sharpe": float(np.mean(sharpes)) if n else 0.0,
            "positive": pos,
            "n": n,
        }
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--exit-modes", nargs="*", default=None)
    ap.add_argument("--symbols", nargs="*", default=SYMBOLS)
    ap.add_argument("--periods", nargs="*", default=None)
    args = ap.parse_args()

    kinetic_base, risk_cfg, _ = build_components(CONFIG_PATH)
    fetcher = DataFetcher()

    exit_modes = args.exit_modes or (EXH_MODES + ["hypothesis"])
    symbols = args.symbols
    periods = [(p[0], p[1], p[2], p[3], p[4]) for p in PERIODS
               if args.periods is None or p[0] in args.periods]

    # Optional hypothesis hook
    hypothesis_fn = None
    try:
        from hypothesis_patch import apply_hypothesis  # type: ignore
        hypothesis_fn = apply_hypothesis
    except Exception:
        hypothesis_fn = None

    all_results = {}
    t0 = time.time()
    for sym in symbols:
        for per in periods:
            key = (sym, per[0])
            print(f"[{time.time()-t0:6.1f}s] {sym} {per[0]} ...", flush=True)
            try:
                res = run_one_cell(fetcher, sym, per, kinetic_base, risk_cfg,
                                   exit_modes, use_cache=not args.no_cache,
                                   hypothesis_fn=hypothesis_fn)
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}"}
            all_results[key] = res
            if "error" in res:
                print(f"    ERROR: {res['error']}")
                continue
            for mode in exit_modes:
                if mode in res:
                    r = res[mode]
                    print(f"    {mode:18s} net={r['net']:7.2f}% sharpe={r['sharpe']:5.2f} "
                          f"(bar={r['sharpe_bar']:.2f}) trades={r['trades']:3d} win%={r['win_rate']:4.1f}")

    # Aggregate
    print("\n" + "=" * 80)
    print("AGGREGATE (9 cells: 3 symbols x 3 periods)")
    print("=" * 80)
    agg = aggregate(all_results, exit_modes)
    print(f"{'mode':22s} {'avg_net':>10s} {'avg_sharpe':>12s} {'pos':>6s} {'n':>4s}")
    for mode in exit_modes:
        a = agg[mode]
        print(f"{mode:22s} {a['avg_net']:9.2f}% {a['avg_sharpe']:12.2f} "
              f"{a['positive']:3d}/{a['n']:2d}  {a['n']:4d}")

    # baseline reference
    print("\nbaseline reference: kinetic_trail avg +4.22% sharpe 0.48 6/9 positive")

    # Save raw results
    out_json = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exit_modes": exit_modes,
        "results": {f"{s}|{p}": v for (s, p), v in all_results.items()},
        "aggregate": agg,
    }
    with open("/workspace/.cache/last_run.json", "w") as f:
        json.dump(out_json, f, indent=2, default=str)
    print(f"\nsaved /workspace/.cache/last_run.json (elapsed {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
