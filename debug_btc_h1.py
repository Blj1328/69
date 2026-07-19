"""debug: 分析 BTC 2024H1 为何 sharpe=-5.02, 检查 trade 详情."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from dataclasses import replace
from kmt.config import from_file
from kmt.indicators import calibrate_thresholds, compute_all
from kmt.backtest import BacktestConfig, run_backtest
from kmt.risk import RiskConfig
from kmt.signals import generate_signals
from full_validate import slice_period, slice_period_1d

df4 = pd.read_parquet("/workspace/.cache/BTCUSDT_4h.parquet")
df1 = pd.read_parquet("/workspace/.cache/BTCUSDT_1d.parquet")

kcfg, rcfg, bcfg, scfg, _ = from_file("/workspace/config.yaml")

# BTC 2024H1
df_in = slice_period(df4, "2023-07-01", "2023-12-31")
df1_in = slice_period_1d(df1, "2023-07-01", "2023-12-31")
df_out = slice_period(df4, "2024-01-01", "2024-06-30")
df1_out = slice_period_1d(df1, "2024-01-01", "2024-06-30")

in_all = compute_all(df_in, kcfg, tf_frames={"1d": df1_in})
kcal = calibrate_thresholds(in_all, kcfg)
print(f"calibrated: price_dev_thr={kcal.price_dev_threshold:.5f} dif_zero_min_pct={kcal.dif_zero_min_pct:.5f}")

out_all = compute_all(df_out, kcal, tf_frames={"1d": df1_out})
sig = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg)
# 防数据泄露: 缓冲期信号置零
out_start = pd.Timestamp("2024-01-01", tz="UTC")
buf_mask = sig.index < out_start
for col in [c for c in sig.columns if c.startswith("signal")]:
    sig.loc[buf_mask, col] = 0

bcfg_kt = replace(BacktestConfig(), exit_mode="kinetic_trail", allow_short=True)
r = run_backtest(sig, rcfg, bcfg_kt, signal_col="signal_lenient")
print(f"\n=== BTC 2024H1 kinetic_trail lenient ===")
print(f"net={r['net_pct']:+.2f}% sharpe={r['sharpe']:.2f} n={r['n_trades']} wr={r['win_rate']:.2f} max_dd={r['max_dd_pct']:.2f}%")
print(f"reasons: {dict(pd.Series([t['reason'] for t in r['trades']]).value_counts())}")
print(f"side dist: long={sum(1 for t in r['trades'] if t['side']==1)} short={sum(1 for t in r['trades'] if t['side']==-1)}")
print(f"avg pnl by side: long={np.mean([t['pnl_pct'] for t in r['trades'] if t['side']==1])*100 if any(t['side']==1 for t in r['trades']) else 0:.2f}% short={np.mean([t['pnl_pct'] for t in r['trades'] if t['side']==-1])*100 if any(t['side']==-1 for t in r['trades']) else 0:.2f}%")

print("\nall trades:")
for t in r['trades']:
    print(f"  idx={t['entry_idx']}-{t['exit_idx']} side={t['side']} entry={t['entry_raw']:.0f} exit={t['exit_raw']:.0f} pnl={t['pnl_pct']*100:+.2f}% reason={t['reason']} bars={t['bars_held']}")
