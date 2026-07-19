"""Walk-forward validation for KMT strategies.

9 grids = 3 symbols (BTC/ETH/SOL) x 3 periods (2024H1 / 2024H2 / 2025H1).
Each period: first 6 months in-sample calibrate_thresholds -> last 6 months OOS test.
Compare baseline atr_spec / kinetic_trail / new hypothesis.

Baseline reference: kinetic_trail 9-grid avg net +4.22% sharpe 0.48 6/9 positive.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kmt.config import build_components
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest, BacktestConfig
from kmt.data import DataFetcher

CACHE_DIR = "/workspace/.cache"
os.makedirs(CACHE_DIR, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
PERIODS = [
    ("2024H1", "2023-07-01", "2024-06-30", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-12-31", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2025-06-30", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]

HYPOTHESIS_NAME = os.environ.get("KMT_HYP", "baseline_kinetic_trail")


def fetch_cached(symbol: str, interval: str, start: str, end: str, fetcher: DataFetcher) -> pd.DataFrame:
    h = abs(hash((symbol, interval, start, end)))
    path = f"{CACHE_DIR}/{symbol}_{interval}_{start}_{end}.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = fetcher.fetch_klines(
        symbol, interval,
        int(pd.Timestamp(start, tz="UTC").timestamp() * 1000),
        int(pd.Timestamp(end, tz="UTC").timestamp() * 1000),
    )
    if df.empty:
        raise RuntimeError(f"empty data for {symbol} {interval} {start}-{end}")
    df.to_parquet(path)
    return df


def enrich(df_main: pd.DataFrame, df_ht: pd.DataFrame, kcfg) -> pd.DataFrame:
    """Compute indicators + signals. df_ht is higher-TF (1d) frame with its own DIF."""
    # compute DIF on higher TF
    from kmt.indicators import compute_macd, ema
    ht = df_ht.copy()
    dif, dea, hist = compute_macd(ht["close"], kcfg)
    ht["dif"] = dif
    ht["dea"] = dea
    ht["hist"] = hist

    enriched = compute_all(df_main, kcfg, higher_tf_aligned=None)
    enriched = generate_signals(enriched, kcfg, higher_tf_df=ht)
    return enriched


def slice_by_date(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC")
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    df = df.copy()
    df.index = idx
    return df.loc[(df.index >= s) & (df.index <= e)]


def run_one_grid(
    symbol: str, period: Tuple, fetcher: DataFetcher,
    kcfg_base, rcfg, exit_mode: str, signal_mode: str = "lenient",
) -> Dict:
    name, full_s, full_e, in_s, in_e, oos_s, oos_e = period
    df_main = fetch_cached(symbol, "4h", full_s, full_e, fetcher)
    df_ht = fetch_cached(symbol, "1d", full_s, full_e, fetcher)

    # in-sample calibration
    kcfg_cal = replace(kcfg_base)
    in_sample_main = slice_by_date(df_main, in_s, in_e)
    kcfg_cal = calibrate_thresholds(in_sample_main, kcfg_cal)

    # full enrich with calibrated thresholds
    enriched = enrich(df_main, df_ht, kcfg_cal)

    oos = slice_by_date(enriched, oos_s, oos_e)
    bcfg = BacktestConfig(exit_mode=exit_mode, signal_mode=signal_mode)
    res = backtest(oos, kcfg_cal, rcfg, bcfg)
    res["symbol"] = symbol
    res["period"] = name
    res["exit_mode"] = exit_mode
    res["signal_mode"] = signal_mode
    res["calib_price_dev"] = kcfg_cal.calib_price_dev
    res["calib_dif_norm"] = kcfg_cal.calib_dif_norm
    res["oos_bars"] = len(oos)
    return res


def summarize(results: List[Dict]) -> Dict:
    nets = [r["net_return_pct"] for r in results]
    shrs = [r["sharpe"] for r in results]
    pos = sum(1 for n in nets if n > 0)
    return {
        "avg_net": float(np.mean(nets)),
        "avg_sharpe": float(np.mean(shrs)),
        "positive": pos,
        "total": len(nets),
        "nets": nets,
        "shrs": shrs,
    }


def main():
    comp = build_components("/workspace/config.yaml")
    kcfg_base = comp.kinetic
    rcfg = comp.risk
    fetcher = DataFetcher()

    exit_modes = ["atr_spec", "kinetic_trail"]
    if HYPOTHESIS_NAME not in ("baseline_kinetic_trail", "baseline"):
        exit_modes.append(HYPOTHESIS_NAME)
    # always include hypothesis if explicitly set & not baseline
    if HYPOTHESIS_NAME == "baseline_kinetic_trail":
        exit_modes = ["atr_spec", "kinetic_trail"]

    print(f"=== KMT walk-forward | hypothesis={HYPOTHESIS_NAME} ===")
    all_results: Dict[str, List[Dict]] = {m: [] for m in exit_modes}

    for period in PERIODS:
        for symbol in SYMBOLS:
            for mode in exit_modes:
                try:
                    r = run_one_grid(symbol, period, fetcher, kcfg_base, rcfg, mode, "lenient")
                    all_results[mode].append(r)
                    print(f"  {symbol:8s} {period[0]} {mode:18s} "
                          f"net={r['net_return_pct']:7.2f}% sharpe={r['sharpe']:6.2f} "
                          f"trades={r['n_trades']:3d} win%={r['win_rate']:5.1f} "
                          f"calib_pdv={r['calib_price_dev']:.4f} calib_dnv={r['calib_dif_norm']:.5f}")
                except Exception as e:
                    print(f"  ERROR {symbol} {period[0]} {mode}: {e}")
                    all_results[mode].append({
                        "symbol": symbol, "period": period[0], "exit_mode": mode,
                        "signal_mode": "lenient", "net_return_pct": 0.0, "sharpe": 0.0,
                        "n_trades": 0, "win_rate": 0.0, "calib_price_dev": 0.0,
                        "calib_dif_norm": 0.0, "oos_bars": 0,
                    })

    print("\n=== SUMMARY ===")
    for mode in exit_modes:
        s = summarize(all_results[mode])
        print(f"{mode:18s} avg_net={s['avg_net']:7.2f}% avg_sharpe={s['avg_sharpe']:6.2f} "
              f"positive={s['positive']}/{s['total']}  nets={[round(n,2) for n in s['nets']]}")

    # write summary to disk for iterate_log
    out = {
        "hypothesis": HYPOTHESIS_NAME,
        "modes": {
            m: summarize(all_results[m]) for m in exit_modes
        },
        "results": all_results,
    }
    import json
    with open(f"/workspace/.cache/wf_result_{HYPOTHESIS_NAME}.json", "w") as f:
        json.dump(out, f, default=str, indent=2)
    print(f"\nwrote /workspace/.cache/wf_result_{HYPOTHESIS_NAME}.json")


if __name__ == "__main__":
    main()
