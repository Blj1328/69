"""debug: BTC 2024H1 假设D基线 trade 详情."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from dataclasses import replace
from kmt.config import from_file
from kmt.indicators import calibrate_thresholds, compute_all
from kmt.backtest import BacktestConfig, run_backtest
from kmt.risk import RiskConfig
from kmt.signals import generate_signals, SignalConfig
from full_validate import slice_period, slice_period_1d

df4 = pd.read_parquet("/workspace/.cache/BTCUSDT_4h.parquet")
df1 = pd.read_parquet("/workspace/.cache/BTCUSDT_1d.parquet")

kcfg, rcfg, bcfg, scfg, _ = from_file("/workspace/config.yaml")

df_in = slice_period(df4, "2023-07-01", "2023-12-31")
df1_in = slice_period_1d(df1, "2023-07-01", "2023-12-31")
df_out = slice_period(df4, "2024-01-01", "2024-06-30")
df1_out = slice_period_1d(df1, "2024-01-01", "2024-06-30")

in_all = compute_all(df_in, kcfg, tf_frames={"1d": df1_in})
kcal = calibrate_thresholds(in_all, kcfg)
out_all = compute_all(df_out, kcal, tf_frames={"1d": df1_out})

# 假设D: 高波动过滤
scfg_filtered = replace(scfg, max_atr_pct=0.04)
sig = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_filtered)
out_start = pd.Timestamp("2024-01-01", tz="UTC")
buf_mask = sig.index < out_start
for col in [c for c in sig.columns if c.startswith("signal")]:
    sig.loc[buf_mask, col] = 0

bcfg_kz = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True)
r = run_backtest(sig, rcfg, bcfg_kz, signal_col="signal_lenient")
print(f"=== BTC 2024H1 假设D (kinetic_zero + 高波动过滤) ===")
print(f"net={r['net_pct']:+.2f}% sharpe={r['sharpe']:.2f} n={r['n_trades']} wr={r['win_rate']:.2f}")
print(f"reasons: {dict(pd.Series([t['reason'] for t in r['trades']]).value_counts())}")
print(f"side: long={sum(1 for t in r['trades'] if t['side']==1)} short={sum(1 for t in r['trades'] if t['side']==-1)}")
print(f"avg pnl: long={np.mean([t['pnl_pct'] for t in r['trades'] if t['side']==1])*100 if any(t['side']==1 for t in r['trades']) else 0:.2f}% short={np.mean([t['pnl_pct'] for t in r['trades'] if t['side']==-1])*100 if any(t['side']==-1 for t in r['trades']) else 0:.2f}%")

# 检查 ADX 分布
print(f"\nADX stats: min={sig['adx'].min():.1f} median={sig['adx'].median():.1f} max={sig['adx'].max():.1f}")
print(f"ADX>20 比例: {(sig['adx']>20).mean()*100:.1f}%")
print(f"ADX>25 比例: {(sig['adx']>25).mean()*100:.1f}%")

# 检查信号触发时的 ADX
sig_mask = sig['signal_lenient'] != 0
print(f"\n信号触发时 ADX: min={sig.loc[sig_mask,'adx'].min():.1f} median={sig.loc[sig_mask,'adx'].median():.1f} max={sig.loc[sig_mask,'adx'].max():.1f}")
print(f"信号触发时 ADX>20 比例: {(sig.loc[sig_mask,'adx']>20).mean()*100:.1f}%")

# trade详情
print("\nall trades:")
for t in r['trades']:
    adx_at_entry = sig.iloc[t['entry_idx']]['adx']
    print(f"  idx={t['entry_idx']}-{t['exit_idx']} side={t['side']} entry={t['entry_raw']:.0f} exit={t['exit_raw']:.0f} pnl={t['pnl_pct']*100:+.2f}% reason={t['reason']} bars={t['bars_held']} adx={adx_at_entry:.1f}")
