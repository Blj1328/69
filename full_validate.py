"""Full walk-forward validation: 3 symbols × 3 periods × 3 exit modes.

Compares atr_spec (reference), kinetic_trail (current baseline), kinetic_baseline3 (new hypothesis).
Walk-forward: per period, prior 6 months calibrate_thresholds -> out-of-sample 6 months test.
9 cells = 3 symbols (BTC/ETH/SOL) × 3 periods (2024H1 / 2024H2 / 2025H1).
"""
from __future__ import annotations

import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from kmt.config import load_config, build_components
from kmt.data import DataFetcher, INTERVAL_MS
from kmt.indicators import KineticConfig, calibrate_thresholds, compute_all
from kmt.signals import generate_signals
from kmt.backtest import backtest, summarize
from kmt.risk import RiskConfig

warnings.filterwarnings("ignore")

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# (test_label, test_start, test_end, calib_start, calib_end)
PERIODS = [
    ("2024H1", "2024-01-01", "2024-07-01", "2023-07-01", "2024-01-01"),
    ("2024H2", "2024-07-01", "2025-01-01", "2024-01-01", "2024-07-01"),
    ("2025H1", "2025-01-01", "2025-07-01", "2024-07-01", "2025-01-01"),
]
EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_baseline3"]

FETCH_FROM = "2023-06-01"   # extra month buffer before earliest calib start
FETCH_TO   = "2025-07-01"


def to_ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def fetch_symbol(fetcher: DataFetcher, symbol: str):
    """Fetch 4h and 1d klines for symbol covering [FETCH_FROM, FETCH_TO]."""
    start_ms = to_ms(FETCH_FROM)
    end_ms = to_ms(FETCH_TO)
    print(f"  fetching {symbol} 4h ...", flush=True)
    df4 = fetcher.klines(symbol, "4h", start_ms, end_ms)
    print(f"    4h bars: {len(df4)}", flush=True)
    print(f"  fetching {symbol} 1d ...", flush=True)
    df1d = fetcher.klines(symbol, "1d", start_ms, end_ms)
    print(f"    1d bars: {len(df1d)}", flush=True)
    return df4, df1d


def prep_aux_1d(df1d: pd.DataFrame, kcfg: KineticConfig) -> pd.DataFrame:
    """Compute za_long/za_short on 1d frame for concordance alignment."""
    aux = compute_all(df1d, kcfg)
    return aux


def run_cell(df4_full: pd.DataFrame, aux_1d_full: pd.DataFrame,
             test_label: str, test_start: str, test_end: str,
             calib_start: str, calib_end: str,
             kcfg_template: KineticConfig, rcfg: RiskConfig):
    """Single walk-forward cell: calibrate on [calib_start, calib_end), test on [test_start, test_end)."""
    calib_df = df4_full.loc[calib_start:calib_end].copy()
    test_df = df4_full.loc[test_start:test_end].copy()
    if len(calib_df) < 200 or len(test_df) < 100:
        return None

    # 1) calibrate thresholds on in-sample
    kcfg_cal = KineticConfig(**{k: getattr(kcfg_template, k) for k in kcfg_template.__dataclass_fields__})
    kcfg_cal = calibrate_thresholds(calib_df, kcfg_cal)

    # 2) generate signals on test period with calibrated cfg + 1d aux (full 1d; lookup is causal via searchsorted)
    sig = generate_signals(test_df, {"1d": aux_1d_full}, kcfg_cal)

    # 3) backtest each exit mode
    out = {}
    for mode in EXIT_MODES:
        trades = backtest(sig, rcfg, exit_mode=mode, signal_col="signal_lenient")
        sm = summarize(trades, len(sig))
        out[mode] = sm
    return out


def main():
    cfg_path = "/workspace/config.yaml"
    cfg = load_config(cfg_path)
    kcfg, rcfg = build_components(cfg)
    fetcher = DataFetcher()

    # Cache fetched data per symbol
    cache = {}
    for sym in SYMBOLS:
        t0 = time.time()
        df4, df1d = fetch_symbol(fetcher, sym)
        # ensure close_time column on 4h (already from fetcher)
        cache[sym] = (df4, df1d)
        print(f"  {sym} fetched in {time.time()-t0:.1f}s", flush=True)

    # Pre-compute 1d aux per symbol (template cfg; za_long/za_short don't depend on calibrated thresholds
    # because calibration only changes price_dev/dif_norm thresholds, not the structural pattern flags --
    # but to be safe we recompute per cell with the calibrated cfg below. Here we use template for the
    # aux since 1d trend direction is structural.)
    aux_cache = {sym: prep_aux_1d(cache[sym][1], kcfg) for sym in SYMBOLS}

    # Run 9 cells
    results = {}  # (sym, period) -> {mode: summary}
    print("\n=== walk-forward cells ===", flush=True)
    for sym in SYMBOLS:
        df4, df1d = cache[sym]
        aux_1d = aux_cache[sym]
        for (plabel, tstart, tend, cstart, cend) in PERIODS:
            t0 = time.time()
            r = run_cell(df4, aux_1d, plabel, tstart, tend, cstart, cend, kcfg, rcfg)
            results[(sym, plabel)] = r
            if r is None:
                print(f"  {sym} {plabel}: SKIP (insufficient data)", flush=True)
                continue
            kt = r.get("kinetic_trail", {})
            kb = r.get("kinetic_baseline3", {})
            print(f"  {sym} {plabel}  trail:net={kt.get('net_pct',0):.2f}% sh={kt.get('sharpe',0):.2f} n={kt.get('n_trades',0)} | "
                  f"baseline3:net={kb.get('net_pct',0):.2f}% sh={kb.get('sharpe',0):.2f} n={kb.get('n_trades',0)}  "
                  f"[{time.time()-t0:.1f}s]", flush=True)

    # Aggregate per exit mode
    print("\n=== AGGREGATE (9 cells) ===", flush=True)
    print(f"{'mode':<22}{'avg_net%':>10}{'avg_sharpe':>12}{'pos_cells':>12}{'avg_n':>8}", flush=True)
    agg = {}
    for mode in EXIT_MODES:
        nets, sharps, pos, ns = [], [], 0, []
        for (sym, plabel), r in results.items():
            if r is None:
                continue
            sm = r.get(mode)
            if sm is None:
                continue
            nets.append(sm["net_pct"])
            sharps.append(sm["sharpe"])
            ns.append(sm["n_trades"])
            if sm["net_pct"] > 0:
                pos += 1
        n_cells = len(nets)
        avg_net = float(np.mean(nets)) if nets else 0.0
        avg_sh = float(np.mean(sharps)) if sharps else 0.0
        avg_n = float(np.mean(ns)) if ns else 0.0
        agg[mode] = {"avg_net": avg_net, "avg_sharpe": avg_sh, "pos": pos, "n_cells": n_cells, "avg_n": avg_n}
        print(f"{mode:<22}{avg_net:>10.2f}{avg_sh:>12.2f}{pos:>12}/{n_cells:<8}{avg_n:>8.1f}", flush=True)

    # Print full cell matrix
    print("\n=== CELL MATRIX (net% / sharpe / n_trades) ===", flush=True)
    header = f"{'symbol':<10}" + "".join(f"{p:>22}" for p, *_ in PERIODS)
    print(header, flush=True)
    for sym in SYMBOLS:
        row = f"{sym:<10}"
        for (plabel, *_rest) in PERIODS:
            r = results.get((sym, plabel))
            if r is None:
                row += f"{'SKIP':>22}"
                continue
            kt = r["kinetic_trail"]
            kb = r["kinetic_baseline3"]
            asp = r["atr_spec"]
            cell = f"a={asp['net_pct']:+.1f}/{asp['sharpe']:.2f} t={kt['net_pct']:+.1f}/{kt['sharpe']:.2f} b={kb['net_pct']:+.1f}/{kb['sharpe']:.2f}"
            row += f"{cell:>22}"
        print(row, flush=True)

    # Decision
    print("\n=== DECISION ===", flush=True)
    base = agg["kinetic_trail"]
    new = agg["kinetic_baseline3"]
    print(f"baseline kinetic_trail : net={base['avg_net']:.2f}% sharpe={base['avg_sharpe']:.2f} pos={base['pos']}/{base['n_cells']}", flush=True)
    print(f"new     kinetic_baseline3: net={new['avg_net']:.2f}% sharpe={new['avg_sharpe']:.2f} pos={new['pos']}/{new['n_cells']}", flush=True)
    keep = (new["avg_net"] > base["avg_net"]) and (new["avg_sharpe"] > base["avg_sharpe"])
    print(f"KEEP kinetic_baseline3? {keep}", flush=True)

    # Persist machine-readable JSON
    import json
    out_path = "/workspace/validate_results.json"
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "cells": {f"{s}|{p}": results.get((s, p)) for s in SYMBOLS for (p, *_) in PERIODS},
        "aggregate": agg,
        "decision_keep": keep,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
