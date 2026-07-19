"""full_validate.py: walk-forward validation of Song Jianyi K-line Kinetic Theory.

3 symbols (BTC/ETH/SOL) x 3 OOS periods (2024H1/2024H2/2025H1) = 9 cells.
For each cell: in-sample = 6 months PRIOR to OOS → calibrate_thresholds → OOS test.
Compares: atr_spec / kinetic_trail (baselines) / kinetic_floor (new hypothesis).

Baseline reference: kinetic_trail 9-cell avg net +4.22% sharpe 0.48 6/9 positive.
Keep new hypothesis only if net > 4.22% AND sharpe > 0.48.
"""
import os
import sys
import time
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, '/workspace')

from kmt.config import build_from_file
from kmt.data import DataFetcher
from kmt.indicators import compute_all, calibrate_thresholds, KineticConfig
from kmt.signals import generate_signals
from kmt.backtest import backtest, summarize

SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']
# (name, IS_start, IS_end, OOS_start, OOS_end)
PERIODS = [
    ('2024H1', '2023-07-01', '2023-12-31', '2024-01-01', '2024-06-30'),
    ('2024H2', '2024-01-01', '2024-06-30', '2024-07-01', '2024-12-31'),
    ('2025H1', '2024-07-01', '2024-12-31', '2025-01-01', '2025-06-30'),
]
EXIT_MODES = ['atr_spec', 'kinetic_trail']  # kinetic_floor tested R1, rolled back (-5.84%/-1.77 vs -0.17%/-0.44)
CACHE_PATH = '/workspace/.data_cache.pkl'
DATA_START = '2023-06-01'  # buffer before IS start
DATA_END = '2025-07-01'


def ts(date_str):
    return int(pd.Timestamp(date_str, tz='UTC').timestamp() * 1000)


def fetch_all(fetcher):
    """Fetch 4h and 1d data for all symbols. Cache to disk."""
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, 'rb') as f:
            return pickle.load(f)
    data = {}
    for sym in SYMBOLS:
        print(f"  fetching {sym} 4h...", flush=True)
        df_4h = fetcher.fetch_klines(sym, '4h', ts(DATA_START), ts(DATA_END))
        print(f"  fetching {sym} 1d...", flush=True)
        df_1d = fetcher.fetch_klines(sym, '1d', ts(DATA_START), ts(DATA_END))
        data[sym] = {'4h': df_4h, '1d': df_1d}
        print(f"    {sym}: 4h={len(df_4h)} bars, 1d={len(df_1d)} bars", flush=True)
    with open(CACHE_PATH, 'wb') as f:
        pickle.dump(data, f)
    return data


def slice_by_date(df, start, end):
    mask = (df.index >= pd.Timestamp(start, tz='UTC')) & (df.index <= pd.Timestamp(end, tz='UTC'))
    return df[mask].copy()


def run():
    cfg_k, cfg_r = build_from_file('/workspace/config.yaml')
    fetcher = DataFetcher()
    print("=== Fetching data ===", flush=True)
    data = fetch_all(fetcher)

    # Pre-compute 1d indicators for concordance (full range, then sliced per period)
    for sym in SYMBOLS:
        data[sym]['1d'] = compute_all(data[sym]['1d'], cfg_k)

    results = {mode: [] for mode in EXIT_MODES}

    for sym in SYMBOLS:
        df_4h_full = data[sym]['4h']
        df_1d_full = data[sym]['1d']
        for period_name, is_s, is_e, oos_s, oos_e in PERIODS:
            df_is = slice_by_date(df_4h_full, is_s, is_e)
            df_oos = slice_by_date(df_4h_full, oos_s, oos_e)
            df_1d_is = slice_by_date(df_1d_full, is_s, is_e)
            df_1d_oos = slice_by_date(df_1d_full, oos_s, oos_e)

            if len(df_is) < 100 or len(df_oos) < 100:
                print(f"  SKIP {sym} {period_name}: IS={len(df_is)} OOS={len(df_oos)} (too short)", flush=True)
                continue

            # Calibrate on IS
            cfg_cal = calibrate_thresholds(df_is, cfg_k)

            # Generate signals on OOS using calibrated config
            df_oos_sig = generate_signals(df_oos, {'1d': df_1d_oos}, cfg_cal, cfg_r)

            for mode in EXIT_MODES:
                trades = backtest(df_oos_sig, cfg_r, signal_col='signal_lenient',
                                  exit_mode=mode, trail_atr_mult=2.0)
                stats = summarize(trades)
                stats['symbol'] = sym
                stats['period'] = period_name
                stats['exit_mode'] = mode
                results[mode].append(stats)
                print(f"  {sym} {period_name} {mode}: net={stats['net_return']*100:+.2f}% "
                      f"sharpe={stats['sharpe']:.2f} trades={stats['num_trades']} "
                      f"win={stats['win_rate']*100:.0f}%", flush=True)

    # Summary
    print("\n" + "=" * 80, flush=True)
    print("=== SUMMARY (9 cells per mode: 3 symbols x 3 periods) ===", flush=True)
    print(f"{'mode':<16} {'avg_net':>10} {'avg_sharpe':>12} {'positive':>10} {'avg_trades':>12}", flush=True)
    print("-" * 64, flush=True)
    summary = {}
    for mode in EXIT_MODES:
        res = results[mode]
        if not res:
            continue
        nets = [r['net_return'] for r in res]
        sharpes = [r['sharpe'] for r in res]
        trades = [r['num_trades'] for r in res]
        avg_net = float(np.mean(nets))
        avg_sharpe = float(np.mean(sharpes))
        pos = sum(1 for x in nets if x > 0)
        avg_tr = float(np.mean(trades))
        summary[mode] = (avg_net, avg_sharpe, pos, avg_tr)
        print(f"{mode:<16} {avg_net*100:>+9.2f}% {avg_sharpe:>12.2f} {pos:>7}/9 {avg_tr:>12.1f}", flush=True)

    # Per-cell detail for each mode
    print("\n=== PER-CELL DETAIL ===", flush=True)
    for mode in EXIT_MODES:
        print(f"\n--- {mode} ---", flush=True)
        for r in results[mode]:
            print(f"  {r['symbol']:>8} {r['period']}: net={r['net_return']*100:+.2f}% "
                  f"sharpe={r['sharpe']:.2f} trades={r['num_trades']} maxdd={r['max_dd']*100:.1f}%", flush=True)

    # Decision vs baseline
    print("\n=== DECISION ===", flush=True)
    base_net, base_sharpe, base_pos, _ = summary.get('kinetic_trail', (0, 0, 0, 0))
    print(f"Baseline (kinetic_trail): net={base_net*100:+.2f}% sharpe={base_sharpe:.2f} pos={base_pos}/9", flush=True)
    if 'kinetic_floor' in summary:
        new_net, new_sharpe, new_pos, _ = summary['kinetic_floor']
        keep = (new_net > base_net) and (new_sharpe > base_sharpe)
        verdict = "KEEP (improves over baseline)" if keep else "ROLLBACK (no improvement)"
        print(f"New (kinetic_floor):      net={new_net*100:+.2f}% sharpe={new_sharpe:.2f} pos={new_pos}/9 → {verdict}", flush=True)

    return results, summary


if __name__ == '__main__':
    run()
