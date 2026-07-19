"""Full walk-forward validation: 3 symbols × 3 periods × 3 exit modes.

Periods:
  2024H1: IS 2023-07-01..2023-12-31  OOS 2024-01-01..2024-07-01
  2024H2: IS 2024-01-01..2024-06-30  OOS 2024-07-01..2025-01-01
  2025H1: IS 2024-07-01..2024-12-31  OOS 2025-01-01..2025-07-01

Each cell: in-sample 4h data calibrates price_dev_threshold & dif_zero_min_pct
(25th/20th percentile), then OOS uses lenient signals + 1d concordance.
Compares exit modes: atr_spec / kinetic_trail / kinetic_baseline.

Baseline reference: kinetic_trail 9-cell avg net +4.22% sharpe 0.48 6/9 positive.
"""
import os, sys, time, json
from datetime import datetime
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kmt.indicators import KineticConfig, calibrate_thresholds
from kmt.signals import generate_signals, SignalConfig
from kmt.backtest import run_backtest, BacktestConfig, compute_metrics
from kmt.risk import RiskConfig
from kmt.data import DataFetcher

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
PERIODS = [
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-07-01"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2025-01-01"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-07-01"),
]
# Round 1: kinetic_baseline (true 0号K线/3号K线) is the new default.
# Round 2 hypothesis: ADX>25 trend filter on top of kinetic_baseline.
# Compare baseline (no ADX filter) vs adx25 (min_adx_filter=25).
EXIT_MODES = ["kinetic_baseline", "kinetic_baseline_adx25", "kinetic_trail"]
DATA_START = "2023-07-01"
DATA_END = "2025-07-01"


def cache_path(symbol: str, interval: str) -> str:
    return os.path.join(CACHE_DIR, f"{symbol}_{interval}.parquet")


def fetch_and_cache(symbol: str, interval: str) -> pd.DataFrame:
    p = cache_path(symbol, interval)
    if os.path.exists(p):
        try:
            return pd.read_parquet(p)
        except Exception:
            pass
    f = DataFetcher()
    df = f.fetch_range(symbol, interval, DATA_START, DATA_END)
    df.to_parquet(p, index=False)
    print(f"  cached {symbol} {interval}: {len(df)} rows -> {p}")
    return df


def load_all():
    data = {}
    for sym in SYMBOLS:
        data[sym] = {
            "4h": fetch_and_cache(sym, "4h"),
            "1d": fetch_and_cache(sym, "1d"),
        }
    return data


def slice_period(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    s = pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start)
    e = pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end)
    if s.tzinfo is None: s = s.tz_localize("UTC")
    if e.tzinfo is None: e = e.tz_localize("UTC")
    return df[(df["open_time"] >= s) & (df["open_time"] < e)].reset_index(drop=True)


def run_cell(sym: str, period: tuple, df4h_full: pd.DataFrame, df1d_full: pd.DataFrame,
             exit_mode: str, base_cfg: KineticConfig):
    pname, is_s, is_e, oos_s, oos_e = period
    is_df4 = slice_period(df4h_full, is_s, is_e)
    is_df1 = slice_period(df1d_full, is_s, is_e)
    oos_df4 = slice_period(df4h_full, oos_s, oos_e)
    oos_df1 = slice_period(df1d_full, oos_s, oos_e)

    if len(is_df4) < 100 or len(oos_df4) < 50:
        return None

    cfg = calibrate_thresholds(is_df4, base_cfg)
    # Round 2: kinetic_baseline_adx25 = kinetic_baseline + ADX>25 filter.
    if exit_mode == "kinetic_baseline_adx25":
        cfg.min_adx_filter = 25.0
        bt_mode = "kinetic_baseline"
    else:
        bt_mode = exit_mode
    oos_sig = generate_signals(oos_df4, cfg, tf_df=oos_df1)
    rc = RiskConfig()
    bt = BacktestConfig(exit_mode=bt_mode)
    df, trades, cash = run_backtest(oos_sig, "signal_lenient", rc, bt)
    m = compute_metrics(trades, df["equity"].values, bt.initial_capital)
    return {
        "symbol": sym, "period": pname, "exit_mode": exit_mode,
        "n_trades": m["n_trades"], "win_rate": m["win_rate"],
        "net_return": m["net_return"], "sharpe": m["sharpe"], "max_dd": m["max_dd"],
        "cfg_price_dev_thr": cfg.price_dev_threshold,
        "cfg_dif_zero_min_pct": cfg.dif_zero_min_pct,
        "cfg_min_adx": cfg.min_adx_filter,
    }


def main():
    print(f"=== full_validate run @ {datetime.now().isoformat(timespec='seconds')} ===")
    print(f"Loading data {DATA_START}..{DATA_END} for {SYMBOLS} ...")
    data = load_all()
    for sym in SYMBOLS:
        print(f"  {sym}: 4h={len(data[sym]['4h'])} 1d={len(data[sym]['1d'])}")

    base_cfg = KineticConfig()  # spec defaults (ema=52, thr=0.025, ...)

    rows = []
    for sym in SYMBOLS:
        for period in PERIODS:
            for mode in EXIT_MODES:
                t0 = time.time()
                r = run_cell(sym, period, data[sym]["4h"], data[sym]["1d"], mode, base_cfg)
                dt = time.time() - t0
                if r is None:
                    print(f"  SKIP {sym} {period[0]} {mode} (insufficient data)")
                    continue
                r["runtime_s"] = dt
                rows.append(r)
                print(f"  {sym:8s} {period[0]} {mode:18s}: net={r['net_return']*100:6.2f}% "
                      f"sharpe={r['sharpe']:5.2f} trades={r['n_trades']:3d} "
                      f"win={r['win_rate']*100:4.1f}% maxdd={r['max_dd']*100:5.1f}%")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "full_validate_results.csv"), index=False)
    print("\n=== SUMMARY by exit_mode (9-cell average) ===")
    summary = df.groupby("exit_mode").agg(
        avg_net=("net_return", "mean"),
        avg_sharpe=("sharpe", "mean"),
        avg_trades=("n_trades", "mean"),
        avg_win=("win_rate", "mean"),
        avg_maxdd=("max_dd", "mean"),
        n_positive=("net_return", lambda x: int((x > 0).sum())),
        n_cells=("net_return", "count"),
    ).reset_index()
    summary["avg_net_pct"] = summary["avg_net"] * 100
    summary["avg_maxdd_pct"] = summary["avg_maxdd"] * 100
    print(summary[["exit_mode", "avg_net_pct", "avg_sharpe", "n_positive", "n_cells",
                   "avg_trades", "avg_win", "avg_maxdd_pct"]].to_string(index=False))

    print("\nBaseline reference: kinetic_trail avg_net=+4.22% sharpe=0.48 6/9 positive")
    print("Round 1 baseline: kinetic_baseline avg_net=+4.32% sharpe=0.43 6/9 positive")
    print("Goal: avg_net>=10% AND sharpe>=1.0 -> switch to monitor mode")

    # Pretty cell table
    pivot = df.pivot_table(values="net_return", index=["symbol", "period"], columns="exit_mode")
    print("\nNet return by cell (rows=symbol/period, cols=exit_mode):")
    print((pivot * 100).round(2).to_string())


if __name__ == "__main__":
    main()
