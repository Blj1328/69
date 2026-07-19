"""experiment: try different direction logics on worst grids."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from dataclasses import replace
from kmt.config import from_file
from kmt.indicators import calibrate_thresholds, compute_all, _concordance_aligned, zero_axis_pattern
from kmt.backtest import BacktestConfig, run_backtest
from kmt.risk import RiskConfig
from kmt.signals import SignalConfig, generate_signals
import kmt.signals as sigmod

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

def make_signals(out_all, kcal, df1_out, direction_mode):
    """生成信号, direction_mode: dif|hist|dif_and_hist|cross."""
    out = out_all.copy()
    tf_frames = {"1d": df1_out}
    if kcal.tf_concordance_need and tf_frames:
        from kmt.indicators import compute_single_tf
        prepared = {k: (v if "ema52" in v.columns else compute_single_tf(v, kcal)) for k, v in tf_frames.items()}
        conc = _concordance_aligned(out, prepared, kcal.tf_concordance_intervals)
    else:
        conc = pd.Series(True, index=out.index)
    out["concordance"] = conc.astype(int)
    out["zero_axis"] = zero_axis_pattern(out, kcal, conc, macd_cond_col="macd_turn").astype(int)
    zero = out["zero_axis"].astype(bool)
    if direction_mode == "dif":
        bull = out["dif"] > 0
        bear = out["dif"] < 0
    elif direction_mode == "hist":
        bull = out["hist"] > 0
        bear = out["hist"] < 0
    elif direction_mode == "dif_and_hist":
        bull = (out["dif"] > 0) & (out["hist"] > 0)
        bear = (out["dif"] < 0) & (out["hist"] < 0)
    elif direction_mode == "cross":
        # DIF 上穿 0 (多头), DIF 下穿 0 (空头)
        bull = (out["dif"] > 0) & (out["dif"].shift(1) <= 0)
        bear = (out["dif"] < 0) & (out["dif"].shift(1) >= 0)
    lenient_long = zero & bull
    lenient_short = zero & bear
    sig = np.where(lenient_long, 1, np.where(lenient_short, -1, 0))
    out["signal_lenient"] = sig
    return out

def run_grid(symbol, period, direction_mode, exit_mode="kinetic_trail"):
    df4 = pd.read_parquet(f"/workspace/.cache/{symbol}_4h.parquet")
    df1 = pd.read_parquet(f"/workspace/.cache/{symbol}_1d.parquet")
    label, in_s, in_e, out_s, out_e = period
    df_in = slice_period(df4, in_s, in_e)
    df1_in = slice_period_1d(df1, in_s, in_e)
    df_out = slice_period(df4, out_s, out_e)
    df1_out = slice_period_1d(df1, out_s, out_e)
    in_all = compute_all(df_in, kcfg, tf_frames={"1d": df1_in})
    kcal = calibrate_thresholds(in_all, kcfg)
    out_all = compute_all(df_out, kcal, tf_frames={"1d": df1_out})
    sig = make_signals(out_all, kcal, df1_out, direction_mode)
    bcfg_x = replace(BacktestConfig(), exit_mode=exit_mode, allow_short=True)
    r = run_backtest(sig, rcfg, bcfg_x, signal_col="signal_lenient")
    return r

PERIODS = [
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

print("=== direction mode comparison (kinetic_trail) ===")
print(f"{'symbol':10s} {'period':8s}  {'dif':>20s}  {'hist':>20s}  {'d_and_h':>20s}  {'cross':>20s}")
for sym in SYMBOLS:
    for p in PERIODS:
        results = {}
        for mode in ["dif", "hist", "dif_and_hist", "cross"]:
            r = run_grid(sym, p, mode, exit_mode="kinetic_trail")
            results[mode] = (r["net_pct"], r["sharpe"], r["n_trades"])
        print(f"{sym:10s} {p[0]:8s}  "
              f"{results['dif'][0]:+7.2f}%/{results['dif'][1]:+5.2f}/n{results['dif'][2]:2d}  "
              f"{results['hist'][0]:+7.2f}%/{results['hist'][1]:+5.2f}/n{results['hist'][2]:2d}  "
              f"{results['dif_and_hist'][0]:+7.2f}%/{results['dif_and_hist'][1]:+5.2f}/n{results['dif_and_hist'][2]:2d}  "
              f"{results['cross'][0]:+7.2f}%/{results['cross'][1]:+5.2f}/n{results['cross'][2]:2d}")

# 汇总
print("\n=== summary (mean across 9 grids) ===")
for mode in ["dif", "hist", "dif_and_hist", "cross"]:
    nets, sharpes, pos = [], [], 0
    for sym in SYMBOLS:
        for p in PERIODS:
            r = run_grid(sym, p, mode, exit_mode="kinetic_trail")
            nets.append(r["net_pct"])
            sharpes.append(r["sharpe"])
            if r["net_pct"] > 0:
                pos += 1
    print(f"  {mode:14s}  mean_net={np.mean(nets):+7.2f}%  mean_sharpe={np.mean(sharpes):+.3f}  pos={pos}/9")
