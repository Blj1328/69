"""Full walk-forward validation: 4h / lenient, 3 symbols x 3 periods.

Walk-forward: for each 6-month test period, calibrate thresholds on the prior
6-month in-sample window, then test out-of-sample. Compare exit modes:
  atr_spec          (fixed 1.5 ATR stop + 3 ATR TP)
  kinetic_trail     (EMA52-0.5*ATR trailing -- BASELINE)
  kinetic_3bar      (true 3号K线 动能底线 trailing -- Round-1 keeper)

Baseline reference: kinetic_trail 9-cell avg net 4.22% / sharpe 0.48 / 6 of 9 positive.
Round-1 keeper: kinetic_3bar 9-cell avg net 7.35% / sharpe -0.15 / 6 of 9 positive.
Round-2 (entry volume confirm) was validated ineffective and rolled back.
"""
from __future__ import annotations
import os
import json
import time
import numpy as np
import pandas as pd

from kmt.config import load_config, build_components
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest, summarize
from kmt.data import DataFetcher, interval_to_ms

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
PERIODS = [
    ("2024H1", "2024-01-01", "2024-07-01"),
    ("2024H2", "2024-07-01", "2025-01-01"),
    ("2025H1", "2025-01-01", "2025-07-01"),
]
IN_SAMPLE_MONTHS = 6
MAIN_INTERVAL = "4h"
# Each entry: (mode_label, exit_mode, signal_col)
RUNS = [
    ("atr_spec",         "atr_spec",     "signal_lenient"),
    ("kinetic_trail",    "kinetic_trail","signal_lenient"),
    ("kinetic_3bar",     "kinetic_3bar", "signal_lenient"),
]
CACHE_DIR = "/workspace/_cache"


def to_ms(dt_str: str) -> int:
    return int(pd.Timestamp(dt_str, tz="UTC").value // 10**6)


def fetch_with_cache(fetcher: DataFetcher, symbol: str, interval: str,
                     start_ms: int, end_ms: int) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = f"{symbol}_{interval}_{start_ms}_{end_ms}.parquet"
    path = os.path.join(CACHE_DIR, key)
    if os.path.exists(path):
        try:
            return pd.read_parquet(path)
        except Exception:
            pass
    df = fetcher.fetch_klines(symbol, interval, start_ms, end_ms)
    if len(df):
        try:
            df.to_parquet(path, index=False)
        except Exception:
            pass
    return df


def run():
    cfg = load_config("/workspace/config.yaml")
    kcfg_base, rcfg, _ = build_components(cfg)
    fetcher = DataFetcher()

    # fetch window covers 6-month in-sample before 2024H1 + buffer, through 2025H1 end
    fetch_start = to_ms("2023-05-01")
    fetch_end = to_ms("2025-07-02")
    ht_buffer = interval_to_ms("1d") * 90  # 1d buffer for concordance alignment

    cache = {}
    for sym in SYMBOLS:
        print(f"[fetch] {sym} ...", flush=True)
        main = fetch_with_cache(fetcher, sym, MAIN_INTERVAL, fetch_start, fetch_end)
        ht = {}
        for iv in kcfg_base.tf_concordance_intervals:
            ht[iv] = fetch_with_cache(fetcher, sym, iv, fetch_start - ht_buffer, fetch_end)
        cache[sym] = (main, ht)
        print(f"  {sym}: {len(main)} 4h bars | 1d: {len(ht.get('1d', []))}", flush=True)

    results = {label: {p[0]: {} for p in PERIODS} for label, _, _ in RUNS}
    detail_rows = []

    for pname, test_start, test_end in PERIODS:
        is_start = pd.Timestamp(test_start, tz="UTC") - pd.DateOffset(months=IN_SAMPLE_MONTHS)
        is_start_ms = int(is_start.value // 10**6)
        te_start_ms = to_ms(test_start)
        te_end_ms = to_ms(test_end)
        for sym in SYMBOLS:
            main, ht = cache[sym]
            # 1) in-sample calibration (indicators with base config)
            full_base = compute_all(main, kcfg_base)
            is_mask = (full_base["open_time"] >= is_start_ms) & (full_base["open_time"] < te_start_ms)
            kcfg_cal = calibrate_thresholds(full_base[is_mask].reset_index(drop=True), kcfg_base)
            # 2) recompute indicators on full with calibrated thresholds (no lookahead: thresholds from in-sample only)
            full_cal = compute_all(main, kcfg_cal)
            full_sig = generate_signals(full_cal, ht, kcfg_cal)
            # 3) slice test period and run each (exit_mode, signal_col) combination
            te_mask = (full_sig["open_time"] >= te_start_ms) & (full_sig["open_time"] < te_end_ms)
            te_sig = full_sig[te_mask].reset_index(drop=True)
            n_sig = int((te_sig["signal_lenient"] != 0).sum()) if "signal_lenient" in te_sig.columns else 0
            n_sig_vol = int((te_sig["signal_lenient_vol"] != 0).sum()) if "signal_lenient_vol" in te_sig.columns else 0
            for label, exit_mode, signal_col in RUNS:
                trades = backtest(te_sig, mode=exit_mode, rcfg=rcfg, signal_col=signal_col)
                s = summarize(trades)
                results[label][pname][sym] = s
                nsig = n_sig_vol if signal_col == "signal_lenient_vol" else n_sig
                detail_rows.append({
                    "period": pname, "symbol": sym, "mode": label,
                    "n_signals": nsig, "n_trades": s["n_trades"],
                    "net_pct": round(s["net_pnl"] * 100, 2),
                    "sharpe": round(s["sharpe"], 3),
                    "win_rate": round(s["win_rate"], 3),
                    "max_dd": round(s["max_dd"] * 100, 2),
                    "pd_thr": round(kcfg_cal.price_dev_threshold, 4),
                    "dz_thr": round(kcfg_cal.dif_zero_min_pct, 5),
                })
        print(f"[done] {pname} (calibrated pd_thr={kcfg_cal.price_dev_threshold:.4f} dz_thr={kcfg_cal.dif_zero_min_pct:.5f})", flush=True)

    # ---- aggregate 9-cell averages per run ----
    print("\n=== 9-cell walk-forward results (4h / lenient) ===")
    print(f"{'mode':<18}{'avg_net%':>10}{'avg_sharpe':>12}{'positive':>10}{'avg_n_tr':>10}")
    agg = {}
    for label, _, _ in RUNS:
        nets, sharpes, pos, ntr = [], [], 0, []
        for pname, _, _ in PERIODS:
            for sym in SYMBOLS:
                s = results[label][pname][sym]
                nets.append(s["net_pnl"])
                sharpes.append(s["sharpe"])
                ntr.append(s["n_trades"])
                if s["net_pnl"] > 0:
                    pos += 1
        avg_net = float(np.mean(nets)) * 100
        avg_sharpe = float(np.mean(sharpes))
        agg[label] = {"avg_net_pct": avg_net, "avg_sharpe": avg_sharpe,
                      "positive": pos, "total_trades": int(sum(ntr))}
        print(f"{label:<18}{avg_net:>10.2f}{avg_sharpe:>12.2f}{pos:>7}/9{sum(ntr)/9:>10.1f}")

    print("\n=== per-cell detail ===")
    for r in detail_rows:
        print(f"  {r['period']} {r['symbol']:>8} {r['mode']:<16} "
              f"net={r['net_pct']:>7.2f}% sharpe={r['sharpe']:>6.2f} "
              f"ntr={r['n_trades']:>3} sig={r['n_signals']:>3} dd={r['max_dd']:>6.1f}%")

    # save machine-readable
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, "last_results.json"), "w") as f:
        json.dump({"agg": agg, "detail": detail_rows}, f, indent=2, default=str)
    return agg, detail_rows


if __name__ == "__main__":
    run()
