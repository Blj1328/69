"""Full walk-forward validation.

3 symbols (BTC/ETH/SOL) x 3 half-year test periods (2024H1/2024H2/2025H1).
Each period: calibrate thresholds on the PRIOR 6-month in-sample window,
then test out-of-sample. Compares exit modes:
  atr_spec      (fixed 1.5ATR stop + 3ATR tp)
  kinetic_trail (baseline: momentum-gated ATR trail, no tp)
  kinetic_line  (hypothesis: structural 动能底线 trailing stop, no tp)

Baseline reference: kinetic_trail 9-cell avg net +4.22% / sharpe 0.48 / 6 of 9 positive.
"""
from __future__ import annotations

import os
import json
import time
import numpy as np
import pandas as pd

from kmt.data import DataFetcher
from kmt.indicators import KineticConfig, compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest, BARS_PER_YEAR_4H
from kmt.risk import RiskConfig
from kmt.config import load_config

CACHE_DIR = "/workspace/data_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SYMBOL_LABEL = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL"}

# (label, in_sample_start, in_sample_end, test_start, test_end)
PERIODS = [
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]

DATA_START = "2023-05-01"
DATA_END = "2025-07-01"
EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_line"]


def _cache_path(symbol: str, interval: str) -> str:
    return os.path.join(CACHE_DIR, f"{symbol}_{interval}.csv")


def fetch_and_cache(symbol: str, interval: str, fetcher: DataFetcher) -> pd.DataFrame:
    path = _cache_path(symbol, interval)
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            # check coverage
            cov_s = int(pd.Timestamp(DATA_START, tz="UTC").timestamp() * 1000)
            cov_e = int(pd.Timestamp(DATA_END, tz="UTC").timestamp() * 1000)
            if df["open_time"].min() <= cov_s and df["open_time"].max() >= cov_e:
                return df
        except Exception:
            pass
    print(f"  fetching {symbol} {interval} ...")
    df = fetcher.fetch_history(symbol, interval, DATA_START, DATA_END)
    df.to_csv(path, index=False)
    return df


def metrics_from_equity(eq_slice: np.ndarray) -> tuple[float, float]:
    if len(eq_slice) < 2:
        return 0.0, 0.0
    net = float(eq_slice[-1] / eq_slice[0] - 1.0)
    rets = np.diff(eq_slice) / eq_slice[:-1]
    rets = rets[np.isfinite(rets)]
    if len(rets) > 1 and rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(BARS_PER_YEAR_4H))
    else:
        sharpe = 0.0
    return net, sharpe


def run_one(symbol: str, df4h: pd.DataFrame, df1d: pd.DataFrame,
            kcfg_base: KineticConfig, rcfg: RiskConfig, period: tuple) -> dict:
    label, in_s, in_e, test_s, test_e = period
    in_s_ms = int(pd.Timestamp(in_s, tz="UTC").timestamp() * 1000)
    test_s_ms = int(pd.Timestamp(test_s, tz="UTC").timestamp() * 1000)
    test_e_ms = int(pd.Timestamp(test_e, tz="UTC").timestamp() * 1000) + 86_400_000 - 1

    # in-sample slice for calibration (default cfg -> price_dev/dif_norm dist)
    is_mask = (df4h["open_time"] >= in_s_ms) & (df4h["open_time"] <= test_s_ms)
    in_sample = df4h.loc[is_mask].copy()
    if len(in_sample) < 100:
        return {m: {"net": 0.0, "sharpe": 0.0, "n": 0} for m in EXIT_MODES}
    in_sample_feat = compute_all(in_sample, kcfg_base)
    kcfg_cal = calibrate_thresholds(in_sample_feat, kcfg_base)

    # generate signals on full 4h with calibrated cfg (causal)
    sig = generate_signals(df4h, {"1d": df1d}, kcfg_cal, main_interval="4h", mode="lenient")

    # restrict to [data_start, test_end] and mask signal before test_start
    sig = sig[sig["open_time"] <= test_e_ms].reset_index(drop=True)
    test_start_idx_arr = np.where(sig["open_time"] >= test_s_ms)[0]
    if len(test_start_idx_arr) == 0:
        return {m: {"net": 0.0, "sharpe": 0.0, "n": 0} for m in EXIT_MODES}
    test_start_idx = int(test_start_idx_arr[0])
    test_end_idx = len(sig) - 1

    out = {}
    for mode in EXIT_MODES:
        sig_mode = sig.copy()
        # mask signal to 0 before test window (no trades outside test)
        pre_mask = sig_mode.index < test_start_idx
        sig_mode.loc[pre_mask, "signal"] = 0
        sig_mode.loc[pre_mask, "signal_lenient"] = 0
        sig_mode.loc[pre_mask, "signal_strict"] = 0
        res = backtest(sig_mode, kcfg_cal, rcfg, exit_mode=mode,
                       signal_col="signal_lenient")
        eq = res["equity_curve"]
        # slice equity to test window
        eq_slice = eq[test_start_idx:test_end_idx + 1]
        net, sharpe = metrics_from_equity(eq_slice)
        out[mode] = {"net": net, "sharpe": sharpe, "n": res["n_trades"],
                     "nL": res["n_long"], "nS": res["n_short"]}
    return out


def main():
    cfg_dict = None
    try:
        kcfg_base, rcfg, cfg_dict = load_config("/workspace/config.yaml")
    except Exception:
        kcfg_base, rcfg = KineticConfig(), RiskConfig()
    print(f"config: ema={kcfg_base.ema_period} pdt={kcfg_base.price_dev_threshold} "
          f"dmp={kcfg_base.dif_zero_min_pct} fee={rcfg.fee_rate} slip={rcfg.slippage}")

    fetcher = DataFetcher()
    data = {}
    for sym in SYMBOLS:
        df4h = fetch_and_cache(sym, "4h", fetcher)
        df1d = fetch_and_cache(sym, "1d", fetcher)
        data[sym] = (df4h, df1d)
        print(f"  {sym}: 4h={len(df4h)} bars, 1d={len(df1d)} bars")

    # results[mode][(symbol,period)] = metrics
    results = {m: {} for m in EXIT_MODES}
    for sym in SYMBOLS:
        df4h, df1d = data[sym]
        for period in PERIODS:
            res = run_one(sym, df4h, df1d, kcfg_base, rcfg, period)
            for m in EXIT_MODES:
                results[m][(sym, period[0])] = res[m]
            plabel = period[0]
            line = f"{SYMBOL_LABEL[sym]} {plabel}: "
            for m in EXIT_MODES:
                r = res[m]
                line += f"{m}={r['net']*100:+.2f}%/sh{r['sharpe']:.2f}(n{r['n']}) "
            print(line)

    # aggregate 9 cells per mode
    print("\n=== 9-cell averages ===")
    summary = {}
    for m in EXIT_MODES:
        nets = [results[m][k]["net"] for k in results[m]]
        shrs = [results[m][k]["sharpe"] for k in results[m]]
        pos = sum(1 for x in nets if x > 0)
        avg_net = float(np.mean(nets)) if nets else 0.0
        avg_shr = float(np.mean(shrs)) if shrs else 0.0
        summary[m] = {"avg_net": avg_net, "avg_sharpe": avg_shr,
                      "pos": pos, "cells": results[m]}
        print(f"  {m:14s}: avg_net={avg_net*100:+.2f}%  avg_sharpe={avg_shr:.2f}  positive={pos}/9")

    print("\nBaseline ref (original, pre-wipe): kinetic_trail +4.22% / 0.48 / 6-of-9")
    serializable = {}
    for m, v in summary.items():
        cells = {"|".join(k): vv for k, vv in v["cells"].items()}
        serializable[m] = {"avg_net": v["avg_net"], "avg_sharpe": v["avg_sharpe"],
                           "pos": v["pos"], "cells": cells}
    with open("/workspace/validate_result.json", "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print("saved /workspace/validate_result.json")
    return summary


if __name__ == "__main__":
    main()
