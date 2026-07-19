"""Walk-forward validation for KMT strategy.

Spec:
- 4h main interval, lenient signal
- 3 symbols (BTCUSDT, ETHUSDT, SOLUSDT) × 3 windows (2024H1, 2024H2, 2025H1) = 9 cells
- Each window: in-sample 6 months for calibrate_thresholds, out-of-sample 6 months test
- Compare exit_modes: atr_spec (reference) / kinetic_trail (baseline) / kinetic_bar3 (hypothesis)
- Baseline reference: kinetic_trail 9-cell avg net +4.22%, sharpe 0.48, 6/9 positive
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from kmt.config import build_components, load_config
from kmt.data import DataFetcher
from kmt.indicators import compute_all, calibrate_thresholds, compute_higher_tf_dif
from kmt.signals import generate_signals
from kmt.backtest import run_backtest, BacktestConfig
from kmt.risk import RiskConfig


def _to_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def fetch_window(fetcher: DataFetcher, symbol: str, start_ms: int, end_ms: int):
    """Fetch 4h and 1d klines for [start_ms, end_ms)."""
    main = fetcher.fetch_klines(symbol, "4h", start_ms, end_ms)
    # For 1d concordance we need ~6 weeks of warmup before start
    pad_ms = 60 * 24 * 3600 * 1000
    hf = fetcher.fetch_klines(symbol, "1d", start_ms - pad_ms, end_ms)
    return main, hf


def run_cell(fetcher: DataFetcher, symbol: str, window: dict, kcfg, rcfg: RiskConfig):
    """Run a single (symbol, window) cell. Returns dict of exit_mode -> result."""
    in_s = _to_ms(window["in_sample_start"])
    in_e = _to_ms(window["in_sample_end"])
    out_s = _to_ms(window["out_sample_start"])
    out_e = _to_ms(window["out_sample_end"])

    # Fetch full range (in_sample_start to out_sample_end) for indicator warmup
    main, hf = fetch_window(fetcher, symbol, in_s, out_e)
    if len(main) < 200:
        return {"error": f"too few main bars: {len(main)}"}

    # Compute higher-TF DIF for concordance
    hf = compute_higher_tf_dif(hf, kcfg)
    kcfg.higher_tf_bars = {"1d": hf}

    # Compute indicators on full main data
    df_full = compute_all(main, kcfg)

    # In-sample calibration: only use bars where open_time in [in_s, in_e]
    in_mask = (df_full["open_time"] >= in_s) & (df_full["open_time"] < in_e)
    df_in = df_full[in_mask].copy()
    if len(df_in) < 100:
        return {"error": f"too few in-sample bars: {len(df_in)}"}
    kcfg_cal = calibrate_thresholds(df_in, kcfg)
    # Re-compute zero_axis pattern with calibrated thresholds (on full data)
    df_full = compute_all(main, kcfg_cal)
    # Generate signals
    df_full = generate_signals(df_full, kcfg_cal)

    # Out-of-sample slice: bars where open_time in [out_s, out_e)
    out_mask = (df_full["open_time"] >= out_s) & (df_full["open_time"] < out_e)
    df_out = df_full[out_mask].copy().reset_index(drop=True)
    if len(df_out) < 50:
        return {"error": f"too few out-sample bars: {len(df_out)}"}

    # Run backtest for each exit_mode
    results = {}
    for mode in ("atr_spec", "kinetic_trail", "kinetic_bar3"):
        bcfg = BacktestConfig(exit_mode=mode, signal_column="signal_lenient")
        res = run_backtest(df_out, rcfg, bcfg)
        results[mode] = res
    return results


def main():
    cfg = load_config()
    kcfg, rcfg = build_components(cfg)
    symbols = cfg["symbols"]
    windows = cfg["walk_forward"]["windows"]

    fetcher = DataFetcher()

    # 9-cell matrix: rows = (symbol, window), cols = exit_mode
    rows = []
    cell_results = {}  # (symbol, window_name) -> {mode: result}
    for sym in symbols:
        for win in windows:
            key = (sym, win["name"])
            print(f"\n=== {sym} {win['name']} ===", flush=True)
            t0 = time.time()
            try:
                res = run_cell(fetcher, sym, win, kcfg, rcfg)
            except Exception as e:
                print(f"  ERROR: {e}", flush=True)
                res = {"error": str(e)}
            cell_results[key] = res
            if "error" in res:
                print(f"  {res['error']}", flush=True)
                for mode in ("atr_spec", "kinetic_trail", "kinetic_bar3"):
                    rows.append({
                        "symbol": sym, "window": win["name"], "mode": mode,
                        "net_pct": float("nan"), "sharpe": float("nan"),
                        "n_trades": 0, "win_rate": float("nan"), "max_dd_pct": float("nan"),
                    })
            else:
                for mode in ("atr_spec", "kinetic_trail", "kinetic_bar3"):
                    r = res[mode]
                    print(f"  {mode:>14}: net={r['net_return_pct']:6.2f}% sharpe={r['sharpe']:5.2f} "
                          f"trades={r['n_trades']:3d} win={r['win_rate']:.2f} maxdd={r['max_drawdown_pct']:6.2f}%",
                          flush=True)
                    rows.append({
                        "symbol": sym, "window": win["name"], "mode": mode,
                        "net_pct": r["net_return_pct"], "sharpe": r["sharpe"],
                        "n_trades": r["n_trades"], "win_rate": r["win_rate"],
                        "max_dd_pct": r["max_drawdown_pct"],
                    })
            print(f"  ({time.time()-t0:.1f}s)", flush=True)

    # Aggregate by mode
    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("WALK-FORWARD SUMMARY (9 cells = 3 symbols × 3 windows)")
    print("=" * 80)
    for mode in ("atr_spec", "kinetic_trail", "kinetic_bar3"):
        sub = df[df["mode"] == mode]
        valid = sub.dropna(subset=["net_pct"])
        n_cells = len(valid)
        avg_net = valid["net_pct"].mean() if n_cells else float("nan")
        avg_sharpe = valid["sharpe"].mean() if n_cells else float("nan")
        n_pos = int((valid["net_pct"] > 0).sum())
        avg_trades = valid["n_trades"].mean() if n_cells else 0
        avg_dd = valid["max_dd_pct"].mean() if n_cells else float("nan")
        print(f"\n  {mode:>14}: avg_net={avg_net:6.2f}%  avg_sharpe={avg_sharpe:5.2f}  "
              f"positive={n_pos}/{n_cells}  avg_trades={avg_trades:.1f}  avg_maxdd={avg_dd:.2f}%")

    # Per-cell detail
    print("\n" + "-" * 80)
    print("PER-CELL DETAIL")
    print("-" * 80)
    pivot_net = df.pivot_table(index=["symbol", "window"], columns="mode", values="net_pct")
    pivot_sharpe = df.pivot_table(index=["symbol", "window"], columns="mode", values="sharpe")
    print("\nNet Return %:")
    print(pivot_net.round(2).to_string())
    print("\nSharpe:")
    print(pivot_sharpe.round(2).to_string())

    # Save to CSV for reference
    df.to_csv("/workspace/walk_forward_results.csv", index=False)
    print("\nSaved /workspace/walk_forward_results.csv")


if __name__ == "__main__":
    main()
