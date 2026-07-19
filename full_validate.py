"""Walk-forward validation: 3 symbols x 3 half-year periods x 3 exit modes.

For each grid (symbol x period):
  - in-sample = 6 months before out-of-sample window
  - calibrate_thresholds on in-sample (25th pct price_dev, 20th pct dif_norm)
  - test on 6-month out-of-sample window
Compare exit modes: atr_spec / kinetic_trail (baseline) / structural_baseline (H1)
"""
from __future__ import annotations

import os, sys, time, pickle
import numpy as np
import pandas as pd
import yaml
from datetime import datetime, timezone

from kmt.config import build_components
from kmt.data import DataFetcher
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
PERIODS = [
    # name, in-sample start/end, out-sample start/end
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]
EXIT_MODES = ["atr_spec", "kinetic_trail", "structural_baseline"]

CACHE_PATH = "/tmp/kmt_data.pkl"


def to_ms(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _shift_days(s: str, days: int) -> str:
    t = pd.Timestamp(s, tz="UTC") + pd.Timedelta(days=days)
    return t.strftime("%Y-%m-%d")


def slice_ts(df: pd.DataFrame, start_str: str, end_str: str) -> pd.DataFrame:
    s = pd.Timestamp(start_str, tz="UTC")
    e = pd.Timestamp(end_str, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return df.loc[(df.index >= s) & (df.index <= e)].copy()


def load_all():
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    cache = {}
    start = to_ms("2023-05-01")
    end = to_ms("2025-07-15")
    for sym in SYMBOLS:
        print(f"  fetch {sym} 4h ...", flush=True)
        df4 = DataFetcher.get(sym, "4h", start, end)
        print(f"  fetch {sym} 1d ...", flush=True)
        df1 = DataFetcher.get(sym, "1d", start, end)
        cache[sym] = {"4h": df4, "1d": df1}
        print(f"    {sym}: 4h {len(df4)} rows, 1d {len(df1)} rows", flush=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)
    return cache


def run_grid(symbol, is_s, is_e, os_s, os_e, exit_mode, data_cache):
    sym_data = data_cache[symbol]
    df4 = sym_data["4h"]
    df1 = sym_data["1d"]

    # in-sample (with 60d warm-up for indicator init)
    is_warm_s = _shift_days(is_s, -60)
    is_df = slice_ts(df4, is_warm_s, is_e)
    # out-sample (with 60d warm-up)
    os_warm_s = _shift_days(os_s, -60)
    os_df_full = slice_ts(df4, os_warm_s, os_e)

    # higher-TF: use 1d data up to out-sample end (1d EMA52 already causal)
    ht_df = df1.loc[df1.index <= pd.Timestamp(os_e, tz="UTC") + pd.Timedelta(days=1)].copy()

    kc, rc = build_components(yaml.safe_load(open("config.yaml")))

    # in-sample: compute indicators (uncalibrated) + calibrate on in-sample window only
    is_full = compute_all(is_df, kc, higher_tf=ht_df)
    is_win = slice_ts(is_full, is_s, is_e)
    if len(is_win) < 50:
        return None
    calibrate_thresholds(is_win, kc)

    # out-sample: re-compute with calibrated kc, then slice to out-sample window
    os_full = compute_all(os_df_full, kc, higher_tf=ht_df)
    os_win = slice_ts(os_full, os_s, os_e)
    if len(os_win) < 50:
        return None
    os_win = generate_signals(os_win, kc)
    res = backtest(os_win, kc, rc, exit_mode=exit_mode, signal_col="signal_lenient")
    res["symbol"] = symbol
    res["period"] = f"{is_s}..{is_e} -> {os_s}..{os_e}"
    return res


def main():
    print("== Loading data ==", flush=True)
    data_cache = load_all()

    all_results = {}
    for em in EXIT_MODES:
        print(f"\n== Exit mode: {em} ==", flush=True)
        grids = []
        for sym in SYMBOLS:
            for pname, is_s, is_e, os_s, os_e in PERIODS:
                t0 = time.time()
                res = run_grid(sym, is_s, is_e, os_s, os_e, em, data_cache)
                dt = time.time() - t0
                if res is None:
                    print(f"  {sym} {pname}: SKIP (insufficient data)", flush=True)
                    continue
                grids.append((sym, pname, res))
                print(
                    f"  {sym} {pname}: net {res['net_pnl_pct']:7.2f}%  "
                    f"sharpe {res['sharpe']:5.2f}  trades {res['n_trades']:3d}  "
                    f"({dt:.1f}s)",
                    flush=True,
                )
        nets = [g[2]["net_pnl_pct"] for g in grids]
        shrs = [g[2]["sharpe"] for g in grids]
        pos = sum(1 for n in nets if n > 0)
        avg_net = float(np.mean(nets)) if nets else 0.0
        avg_shr = float(np.mean(shrs)) if shrs else 0.0
        all_results[em] = {
            "avg_net": avg_net,
            "avg_sharpe": avg_shr,
            "positive": pos,
            "total": len(nets),
            "grids": grids,
        }
        print(
            f"\n>>> {em}: avg net {avg_net:.2f}%  avg sharpe {avg_shr:.2f}  "
            f"positive {pos}/{len(nets)}",
            flush=True,
        )

    print("\n========== SUMMARY ==========")
    print(f"{'exit_mode':25s} {'avg_net%':>10s} {'avg_sharpe':>11s} {'pos':>6s}")
    for em, r in all_results.items():
        print(
            f"{em:25s} {r['avg_net']:10.2f} {r['avg_sharpe']:11.2f} "
            f"{r['positive']:>2d}/{r['total']}"
        )
    # baseline reference: kinetic_trail 9 grids avg net 4.22% sharpe 0.48 6/9 positive
    return all_results


if __name__ == "__main__":
    main()
