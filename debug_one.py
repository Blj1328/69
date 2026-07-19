"""debug one grid: try different direction logics for lenient signal."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from dataclasses import replace
from kmt.config import from_file
from kmt.data import DataFetcher
from kmt.indicators import calibrate_thresholds, compute_all
from kmt.backtest import BacktestConfig, run_backtest
from kmt.risk import RiskConfig
from kmt.signals import generate_signals
import kmt.signals as sigmod

# 抓 BTC 数据
fetcher = DataFetcher()
import os
if not os.path.exists("/workspace/.cache/BTCUSDT_4h.parquet"):
    from full_validate import fetch_symbol
    fetch_symbol("BTCUSDT", fetcher)
df4 = pd.read_parquet("/workspace/.cache/BTCUSDT_4h.parquet")
df1 = pd.read_parquet("/workspace/.cache/BTCUSDT_1d.parquet")
print(f"4h rows: {len(df4)}, 1d rows: {len(df1)}")

kcfg, rcfg, bcfg, scfg, _ = from_file("/workspace/config.yaml")

def slice_period(df, start, end):
    s = pd.Timestamp(start, tz="UTC"); e = pd.Timestamp(end, tz="UTC")
    mask = (df["open_time"] >= s) & (df["open_time"] <= e + pd.Timedelta(days=1))
    return df.loc[mask].copy().set_index("open_time")

def slice_period_1d(df, start, end):
    s = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=10)
    e = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    mask = (df["open_time"] >= s) & (df["open_time"] <= e)
    return df.loc[mask].copy().set_index("open_time")

# BTC 2024H1
df_in = slice_period(df4, "2023-07-01", "2023-12-31")
df1_in = slice_period_1d(df1, "2023-07-01", "2023-12-31")
df_out = slice_period(df4, "2024-01-01", "2024-06-30")
df1_out = slice_period_1d(df1, "2024-01-01", "2024-06-30")
print(f"in: {len(df_in)} out: {len(df_out)}")

in_all = compute_all(df_in, kcfg, tf_frames={"1d": df1_in})
kcal = calibrate_thresholds(in_all, kcfg)
print(f"calibrated: price_dev_thr={kcal.price_dev_threshold:.5f} dif_zero_min_pct={kcal.dif_zero_min_pct:.5f}")

out_all = compute_all(df_out, kcal, tf_frames={"1d": df1_out})
sig = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg)
print(f"signals lenient long={int((sig['signal_lenient']==1).sum())} short={int((sig['signal_lenient']==-1).sum())}")
print(f"signals lenient_v2 long={int((sig['signal_lenient_v2']==1).sum())} short={int((sig['signal_lenient_v2']==-1).sum())}")

bcfg_kt = replace(BacktestConfig(), exit_mode="kinetic_trail", allow_short=True)
r = run_backtest(sig, rcfg, bcfg_kt, signal_col="signal_lenient")
print(f"\n=== current (bull=dif>0) kinetic_trail lenient BTC 2024H1 ===")
print(f"net={r['net_pct']:+.2f}% sharpe={r['sharpe']:.2f} n={r['n_trades']} wr={r['win_rate']:.2f}")
print(f"reasons: {dict(pd.Series([t['reason'] for t in r['trades']]).value_counts())}")
print(f"side dist: long={sum(1 for t in r['trades'] if t['side']==1)} short={sum(1 for t in r['trades'] if t['side']==-1)}")
print(f"avg pnl by side: long={np.mean([t['pnl_pct'] for t in r['trades'] if t['side']==1])*100 if any(t['side']==1 for t in r['trades']) else 0:.2f}% short={np.mean([t['pnl_pct'] for t in r['trades'] if t['side']==-1])*100 if any(t['side']==-1 for t in r['trades']) else 0:.2f}%")

# 打印前5笔 trade
print("\nfirst 5 trades:")
for t in r['trades'][:5]:
    print(f"  idx={t['entry_idx']}-{t['exit_idx']} side={t['side']} entry={t['entry_raw']:.0f} exit={t['exit_raw']:.0f} pnl={t['pnl_pct']*100:+.2f}% reason={t['reason']} bars={t['bars_held']}")
