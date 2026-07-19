"""Full walk-forward validation: 3 symbols x 3 periods x 3 variants.
- Baseline: kinetic_trail + lenient
- Control : atr_spec + lenient
- H1      : kinetic_trail + lenient_hist_confirm (HIST kinetic continuation filter)

Walk-forward: for each test period, calibrate_thresholds on prior 6-month sample-in,
then test on the 6-month sample-out. No full-sample calibration (anti-lookahead).
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")
from kmt.config import load_config, build_components
from kmt.indicators import compute_all, calibrate_thresholds, recompute_zero_axis, KineticConfig
from kmt.signals import compute_signals
from kmt.backtest import backtest, summarize
from kmt.data import DataFetcher

CACHE_DIR = "/workspace/data_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# Each test period = 6 months; calibration = prior 6 months
# Period 2024H1 test: 2024-01-01 ~ 2024-07-01 ; calib: 2023-07-01 ~ 2024-01-01
# Period 2024H2 test: 2024-07-01 ~ 2025-01-01 ; calib: 2024-01-01 ~ 2024-07-01
# Period 2025H1 test: 2025-01-01 ~ 2025-07-01 ; calib: 2024-07-01 ~ 2025-01-01
PERIODS = [
    ("2024H1", "2023-07-01", "2024-01-01", "2024-07-01"),
    ("2024H2", "2024-01-01", "2024-07-01", "2025-01-01"),
    ("2025H1", "2024-07-01", "2025-01-01", "2025-07-01"),
]
DATA_START = "2023-06-01"  # buffer for indicator warmup
DATA_END = "2025-07-05"


def fetch_and_cache(symbol: str, interval: str) -> pd.DataFrame:
    cache = os.path.join(CACHE_DIR, f"{symbol}_{interval}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    fetcher = DataFetcher()
    df = fetcher.fetch_range(symbol, interval, DATA_START, DATA_END)
    with open(cache, "wb") as f:
        pickle.dump(df, f)
    print(f"  cached {symbol} {interval}: {len(df)} rows {df.iloc[0]['open_time']} -> {df.iloc[-1]['open_time']}")
    return df


def add_hist_confirm_signal(df: pd.DataFrame) -> pd.DataFrame:
    """H1: lenient + HIST kinetic continuation filter.
    Long : HIST[i] > 0 and HIST[i] > HIST[i-1] (red bar expanding)
    Short: HIST[i] < 0 and HIST[i] < HIST[i-1] (green bar expanding in abs)
    """
    df = df.copy()
    hist = df["hist"]
    prev_hist = hist.shift(1)
    long_ok = (hist > 0) & (hist > prev_hist)
    short_ok = (hist < 0) & (hist < prev_hist)
    df["signal_long_lenient_histconfirm"] = df["signal_long_lenient"] & long_ok
    df["signal_short_lenient_histconfirm"] = df["signal_short_lenient"] & short_ok
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[df["signal_long_lenient_histconfirm"]] = 1
    sig[df["signal_short_lenient_histconfirm"]] = -1
    df["signal_lenient_histconfirm"] = sig
    return df


def run_variant(df_test: pd.DataFrame, rcfg, exit_mode: str, signal_col: str, label: str) -> dict:
    res = backtest(df_test, rcfg, exit_mode=exit_mode, signal_col=signal_col)
    s = summarize(res, period_months=6)
    s["label"] = label
    s["exit_mode"] = exit_mode
    s["signal_col"] = signal_col
    return s


def main():
    cfg_dict = load_config()
    _, rcfg = build_components(cfg_dict)
    print(f"RiskConfig: stop={rcfg.stop_atr_mult} tp={rcfg.tp_atr_mult} fee={rcfg.fee_rate} slip={rcfg.slippage}")
    # verify round-trip cost
    from kmt.risk import apply_cost
    e = apply_cost(100000, 1, rcfg, is_entry=True)
    x = apply_cost(100000, 1, rcfg, is_entry=False)
    print(f"apply_cost round-trip = {(e-x)/100000*100:.4f}% (expect ~0.31%)")

    # Fetch all data
    print("\n=== Fetching data ===")
    data = {}
    for sym in SYMBOLS:
        data[sym] = {}
        for iv in ["4h", "1d"]:
            data[sym][iv] = fetch_and_cache(sym, iv)

    # Run walk-forward
    results = []
    print("\n=== Walk-forward ===")
    for period_name, calib_start, test_start, test_end in PERIODS:
        for sym in SYMBOLS:
            # fresh kcfg each time (calibration mutates)
            kcfg, _ = build_components(cfg_dict)
            df_4h = data[sym]["4h"].copy()
            df_1d = data[sym]["1d"].copy()
            # compute indicators on full 4h data (warmup buffer before calib_start)
            df_4h = compute_all(df_4h, kcfg)
            # sample-in for calibration
            calib_mask = (df_4h["open_time"] >= pd.Timestamp(calib_start, tz="UTC")) & \
                         (df_4h["open_time"] < pd.Timestamp(test_start, tz="UTC"))
            calib_df = df_4h[calib_mask]
            if len(calib_df) < 50:
                print(f"  SKIP {sym} {period_name}: calib rows={len(calib_df)}")
                continue
            # calibrate on sample-in only
            calibrate_thresholds(calib_df, kcfg)
            # recompute zero_axis with calibrated thresholds on FULL data
            df_4h = recompute_zero_axis(df_4h, kcfg)
            # compute signals (with 1d concordance)
            df_4h = compute_signals(df_4h, kcfg, higher_dfs={"1d": df_1d})
            # add H1 signal
            df_4h = add_hist_confirm_signal(df_4h)
            # slice test period
            test_mask = (df_4h["open_time"] >= pd.Timestamp(test_start, tz="UTC")) & \
                        (df_4h["open_time"] < pd.Timestamp(test_end, tz="UTC"))
            df_test = df_4h[test_mask].reset_index(drop=True)
            if len(df_test) < 50:
                print(f"  SKIP {sym} {period_name}: test rows={len(df_test)}")
                continue
            # run 3 variants
            v1 = run_variant(df_test, rcfg, "kinetic_trail", "signal_lenient", "V1_kinetic_lenient")
            v2 = run_variant(df_test, rcfg, "atr_spec", "signal_lenient", "V2_atrspec_lenient")
            v3 = run_variant(df_test, rcfg, "kinetic_trail", "signal_lenient_histconfirm", "V3_kinetic_histconfirm_H1")
            for v in [v1, v2, v3]:
                v["symbol"] = sym
                v["period"] = period_name
                results.append(v)
            print(f"  {sym} {period_name}: calib_rows={len(calib_df)} test_rows={len(df_test)} "
                  f"sig_lenient_long={int(df_test['signal_long_lenient'].sum())} "
                  f"sig_lenient_short={int(df_test['signal_short_lenient'].sum())} "
                  f"sig_H1_long={int(df_test['signal_long_lenient_histconfirm'].sum())} "
                  f"sig_H1_short={int(df_test['signal_short_lenient_histconfirm'].sum())}")
            print(f"    V1 kinetic+lenient : trades={v1['num_trades']:3d} net={v1['net_return']*100:6.2f}% sharpe={v1['sharpe']:5.2f} win={v1['win_rate']*100:4.1f}%")
            print(f"    V2 atrspec+lenient : trades={v2['num_trades']:3d} net={v2['net_return']*100:6.2f}% sharpe={v2['sharpe']:5.2f} win={v2['win_rate']*100:4.1f}%")
            print(f"    V3 kinetic+H1      : trades={v3['num_trades']:3d} net={v3['net_return']*100:6.2f}% sharpe={v3['sharpe']:5.2f} win={v3['win_rate']*100:4.1f}%")

    # Aggregate
    print("\n=== Aggregate (9 grids = 3 symbols x 3 periods) ===")
    print(f"{'Variant':<28} {'AvgNet%':>8} {'AvgSharpe':>10} {'PosGrids':>9} {'AvgTrades':>10} {'AvgWin%':>8}")
    print("-" * 80)
    baseline_net = 0.0
    baseline_sharpe = 0.0
    baseline_pos = 0
    for label in ["V1_kinetic_lenient", "V2_atrspec_lenient", "V3_kinetic_histconfirm_H1"]:
        rs = [r for r in results if r["label"] == label]
        if not rs:
            continue
        nets = [r["net_return"] for r in rs]
        shrs = [r["sharpe"] for r in rs]
        pos = sum(1 for n in nets if n > 0)
        trades = [r["num_trades"] for r in rs]
        wins = [r["win_rate"] * 100 for r in rs]
        print(f"{label:<28} {np.mean(nets)*100:8.2f} {np.mean(shrs):10.2f} {pos:>3}/9      {np.mean(trades):10.1f} {np.mean(wins):8.1f}")
        if label == "V1_kinetic_lenient":
            baseline_net = np.mean(nets) * 100
            baseline_sharpe = np.mean(shrs)
            baseline_pos = pos

    # Decision
    print("\n=== Decision ===")
    print(f"Baseline (V1 kinetic+lenient): net={baseline_net:.2f}% sharpe={baseline_sharpe:.2f} pos={baseline_pos}/9")
    h1 = [r for r in results if r["label"] == "V3_kinetic_histconfirm_H1"]
    if h1:
        h1_nets = [r["net_return"] for r in h1]
        h1_shrs = [r["sharpe"] for r in h1]
        h1_pos = sum(1 for n in h1_nets if n > 0)
        h1_net = np.mean(h1_nets) * 100
        h1_sharpe = np.mean(h1_shrs)
        print(f"H1 (V3 kinetic+histconfirm): net={h1_net:.2f}% sharpe={h1_sharpe:.2f} pos={h1_pos}/9")
        keep = (h1_net > baseline_net) and (h1_sharpe > baseline_sharpe)
        print(f"Decision: {'KEEP H1' if keep else 'ROLLBACK H1'} (keep iff net>{baseline_net:.2f}% AND sharpe>{baseline_sharpe:.2f})")
        # Target check
        if h1_net >= 10.0 and h1_sharpe >= 1.0:
            print("*** TARGET REACHED: net>=10% AND sharpe>=1.0 -> switch to monitor mode ***")

    # Save results
    with open(os.path.join(CACHE_DIR, "last_results.pkl"), "wb") as f:
        pickle.dump(results, f)
    print(f"\nResults saved to {os.path.join(CACHE_DIR, 'last_results.pkl')}")


if __name__ == "__main__":
    main()
