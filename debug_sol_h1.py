"""debug: 诊断 SOL 2025H1 为何假设C恶化 (-21.98% vs -10.51%)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from dataclasses import replace
from kmt.config import from_file
from kmt.indicators import calibrate_thresholds, compute_all
from kmt.backtest import BacktestConfig, run_backtest
from kmt.risk import RiskConfig
from kmt.signals import generate_signals
from full_validate import slice_period, slice_period_1d

df4 = pd.read_parquet("/workspace/.cache/SOLUSDT_4h.parquet")
df1 = pd.read_parquet("/workspace/.cache/SOLUSDT_1d.parquet")

kcfg, rcfg, bcfg, scfg, _ = from_file("/workspace/config.yaml")

# SOL 2025H1
df_in = slice_period(df4, "2024-07-01", "2024-12-31")
df1_in = slice_period_1d(df1, "2024-07-01", "2024-12-31")
df_out = slice_period(df4, "2025-01-01", "2025-06-30")
df1_out = slice_period_1d(df1, "2025-01-01", "2025-06-30")

in_all = compute_all(df_in, kcfg, tf_frames={"1d": df1_in})
kcal = calibrate_thresholds(in_all, kcfg)
print(f"calibrated: price_dev_thr={kcal.price_dev_threshold:.5f} dif_zero_min_pct={kcal.dif_zero_min_pct:.5f}")

out_all = compute_all(df_out, kcal, tf_frames={"1d": df1_out})
sig = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg)
out_start = pd.Timestamp("2025-01-01", tz="UTC")
buf_mask = sig.index < out_start
for col in [c for c in sig.columns if c.startswith("signal")]:
    sig.loc[buf_mask, col] = 0

print("\n=== SOL 2025H1: kinetic_trail (旧基线) ===")
bcfg_kt = replace(BacktestConfig(), exit_mode="kinetic_trail", allow_short=True)
r_kt = run_backtest(sig, rcfg, bcfg_kt, signal_col="signal_lenient")
print(f"net={r_kt['net_pct']:+.2f}% sharpe={r_kt['sharpe']:.2f} n={r_kt['n_trades']} wr={r_kt['win_rate']:.2f}")
print(f"reasons: {dict(pd.Series([t['reason'] for t in r_kt['trades']]).value_counts())}")
print(f"side: long={sum(1 for t in r_kt['trades'] if t['side']==1)} short={sum(1 for t in r_kt['trades'] if t['side']==-1)}")
print(f"avg pnl: long={np.mean([t['pnl_pct'] for t in r_kt['trades'] if t['side']==1])*100 if any(t['side']==1 for t in r_kt['trades']) else 0:.2f}% short={np.mean([t['pnl_pct'] for t in r_kt['trades'] if t['side']==-1])*100 if any(t['side']==-1 for t in r_kt['trades']) else 0:.2f}%")

print("\n=== SOL 2025H1: kinetic_zero (假设C) ===")
bcfg_kz = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True)
r_kz = run_backtest(sig, rcfg, bcfg_kz, signal_col="signal_lenient")
print(f"net={r_kz['net_pct']:+.2f}% sharpe={r_kz['sharpe']:.2f} n={r_kz['n_trades']} wr={r_kz['win_rate']:.2f}")
print(f"reasons: {dict(pd.Series([t['reason'] for t in r_kz['trades']]).value_counts())}")
print(f"side: long={sum(1 for t in r_kz['trades'] if t['side']==1)} short={sum(1 for t in r_kz['trades'] if t['side']==-1)}")
print(f"avg pnl: long={np.mean([t['pnl_pct'] for t in r_kz['trades'] if t['side']==1])*100 if any(t['side']==1 for t in r_kz['trades']) else 0:.2f}% short={np.mean([t['pnl_pct'] for t in r_kz['trades'] if t['side']==-1])*100 if any(t['side']==-1 for t in r_kz['trades']) else 0:.2f}%")

print("\n=== 对比 trade by trade (假设C) ===")
print(f"{'idx':15s} {'side':5s} {'entry':>10s} {'exit':>10s} {'pnl':>8s} {'reason':15s} {'bars':>5s}")
for t in r_kz['trades']:
    print(f"{t['entry_idx']}-{t['exit_idx']:4d} {t['side']:5d} {t['entry_raw']:10.2f} {t['exit_raw']:10.2f} {t['pnl_pct']*100:+7.2f}% {t['reason']:15s} {t['bars_held']:5d}")

# 看大亏损trade的floor走势
print("\n=== 大亏损trade (pnl<-3%) 的 floor 详情 ===")
for t in r_kz['trades']:
    if t['pnl_pct'] < -0.03:
        print(f"\ntrade idx={t['entry_idx']}-{t['exit_idx']} side={t['side']} entry={t['entry_raw']:.2f} exit={t['exit_raw']:.2f} pnl={t['pnl_pct']*100:+.2f}%")
