"""full_validate.py — 4h/lenient walk-forward 验证 (3标的×3时段, 9格).

3 标的: BTCUSDT / ETHUSDT / SOLUSDT
3 时段: 2024H1 / 2024H2 / 2025H1
每时段: 样本内前6月 calibrate_thresholds 标定 → 样本外6月测试
对比 3 变体:
  - atr_spec      : 固定 1.5ATR 止损 + 3ATR 止盈 (对照)
  - kinetic_trail : 动能底线移动止损 (基线 4.22%/0.48/6正)
  - kinetic_trail + lenient_v2 (假设B: 缩脚伸头入场时机)

数据: 4h 主周期 + 1d 共振, 抓取 2023-07-01 ~ 2025-06-30 (~2年)
"""
from __future__ import annotations

import time
import warnings
from dataclasses import replace
from typing import Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from kmt.backtest import BacktestConfig, run_backtest
from kmt.config import from_file
from kmt.data import DataFetcher
from kmt.indicators import calibrate_thresholds, compute_all
from kmt.risk import RiskConfig
from kmt.signals import generate_signals


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# (label, in_sample_start, in_sample_end, out_sample_start, out_sample_end)
PERIODS = [
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]
DATA_START = "2023-06-01"   # 多取1月缓冲 (EMA52/ATR14预热)
DATA_END   = "2025-07-01"

CACHE_DIR = "/workspace/.cache"


def to_ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def fetch_symbol(symbol: str, fetcher: DataFetcher) -> dict:
    """抓取 4h + 1d, 缓存到 parquet."""
    import os, pathlib
    pathlib.Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    cache_4h = f"{CACHE_DIR}/{symbol}_4h.parquet"
    cache_1d = f"{CACHE_DIR}/{symbol}_1d.parquet"
    if os.path.exists(cache_4h) and os.path.exists(cache_1d):
        df4 = pd.read_parquet(cache_4h)
        df1 = pd.read_parquet(cache_1d)
        return {"4h": df4, "1d": df1}
    print(f"[fetch] {symbol} 4h+1d ...")
    tf = fetcher.fetch_multi_tf(symbol, ["4h", "1d"], to_ms(DATA_START), to_ms(DATA_END))
    tf["4h"].to_parquet(cache_4h)
    tf["1d"].to_parquet(cache_1d)
    return tf


def slice_period(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """4h 主周期: 加 30 天缓冲供 ema52/atr14 预热."""
    s = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=30)
    e = pd.Timestamp(end, tz="UTC")
    mask = (df["open_time"] >= s) & (df["open_time"] <= e + pd.Timedelta(days=1))
    return df.loc[mask].copy().set_index("open_time")


def slice_period_1d(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """1d 共振: 加 90 天缓冲供 1d ema52 预热 (52个交易日)."""
    s = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=90)
    e = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    mask = (df["open_time"] >= s) & (df["open_time"] <= e)
    return df.loc[mask].copy().set_index("open_time")


def run_one_grid(symbol: str, period: Tuple, data: dict,
                 kcfg_base, rcfg: RiskConfig, scfg) -> dict:
    """跑一个 9 格: 返回各变体的统计."""
    label, in_s, in_e, out_s, out_e = period
    df4_full = data["4h"]
    df1_full = data["1d"]

    # 样本内 (用于 calibrate)
    df_in = slice_period(df4_full, in_s, in_e)
    df1_in = slice_period_1d(df1_full, in_s, in_e)
    # 样本外 (用于 test)
    df_out = slice_period(df4_full, out_s, out_e)
    df1_out = slice_period_1d(df1_full, out_s, out_e)

    if len(df_in) < 200 or len(df_out) < 200:
        return {"error": f"insufficient data in={len(df_in)} out={len(df_out)}"}

    # 1) 样本内标定
    in_all = compute_all(df_in, kcfg_base, tf_frames={"1d": df1_in})
    kcal = calibrate_thresholds(in_all, kcfg_base)

    # 2) 样本外测试 (用标定后的 kcal)
    out_all = compute_all(df_out, kcal, tf_frames={"1d": df1_out})
    sig = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg)

    # 关键防数据泄露: slice_period 加了缓冲期供 ema52/atr 预热,
    # 但缓冲期内的信号必须置零 (只算指标, 不算交易)
    out_start = pd.Timestamp(out_s, tz="UTC")
    buf_mask = sig.index < out_start
    for col in [c for c in sig.columns if c.startswith("signal")]:
        sig.loc[buf_mask, col] = 0

    # 假设D: 高波动过滤版信号 (atr/price > 4% 置零)
    from kmt.signals import SignalConfig as SC
    scfg_filtered = replace(scfg, max_atr_pct=0.04)
    sig_filtered = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_filtered)
    sig_filtered.loc[buf_mask, [c for c in sig_filtered.columns if c.startswith("signal")]] = 0

    # 假设E: 高波动过滤 + ADX趋势过滤 (atr/price>4%或ADX<20 置零)
    scfg_adx = replace(scfg, max_atr_pct=0.04, min_adx=20.0)
    sig_adx = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_adx)
    sig_adx.loc[buf_mask, [c for c in sig_adx.columns if c.startswith("signal")]] = 0

    # 假设F: 高波动过滤 + 零轴位置过滤 (atr/price>4%置零, 水上金叉多/水下死叉空)
    scfg_dea = replace(scfg, max_atr_pct=0.04, use_dea_zero_axis=True)
    sig_dea = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_dea)
    sig_dea.loc[buf_mask, [c for c in sig_dea.columns if c.startswith("signal")]] = 0

    # 假设G: 高波动过滤 + 金叉/死叉确认窗口 (atr/price>4%置零, 最近3根内DIF穿DEA)
    scfg_cross = replace(scfg, max_atr_pct=0.04, cross_confirm_window=3)
    sig_cross = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_cross)
    sig_cross.loc[buf_mask, [c for c in sig_cross.columns if c.startswith("signal")]] = 0

    # 假设H: 高波动过滤 + 金叉/死叉确认窗口调优 (w=5更宽, w=2更窄)
    scfg_cross5 = replace(scfg, max_atr_pct=0.04, cross_confirm_window=5)
    sig_cross5 = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_cross5)
    sig_cross5.loc[buf_mask, [c for c in sig_cross5.columns if c.startswith("signal")]] = 0
    scfg_cross2 = replace(scfg, max_atr_pct=0.04, cross_confirm_window=2)
    sig_cross2 = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_cross2)
    sig_cross2.loc[buf_mask, [c for c in sig_cross2.columns if c.startswith("signal")]] = 0

    # 假设I: 高波动过滤 + 金叉/死叉确认 + 1d MACD柱体共振
    scfg_1dh = replace(scfg, max_atr_pct=0.04, cross_confirm_window=3, use_1d_hist_concordance=True)
    sig_1dh = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_1dh)
    sig_1dh.loc[buf_mask, [c for c in sig_1dh.columns if c.startswith("signal")]] = 0

    # 假设K: 波动率position sizing (减仓替代硬过滤)
    # sig_cross_novol: 只cross_confirm_window=3, 无max_atr_pct过滤 (默认max_atr_pct=1.0)
    scfg_cross_novol = replace(scfg, cross_confirm_window=3)
    sig_cross_novol = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_cross_novol)
    sig_cross_novol.loc[buf_mask, [c for c in sig_cross_novol.columns if c.startswith("signal")]] = 0

    # 假设L: 金叉后DIF-DEA发散强度过滤 (在cross基础上叠加|dif-dea|递增)
    scfg_div = replace(scfg, max_atr_pct=0.04, cross_confirm_window=3, use_divergence_filter=True)
    sig_div = generate_signals(out_all, kcal, tf_frames={"1d": df1_out}, scfg=scfg_div)
    sig_div.loc[buf_mask, [c for c in sig_div.columns if c.startswith("signal")]] = 0

    # 3) 跑 5 个变体
    results = {}
    # 变体1: atr_spec + lenient (对照)
    bcfg_atr = replace(BacktestConfig(), exit_mode="atr_spec", allow_short=True)
    results["atr_spec_lenient"] = run_backtest(sig, rcfg, bcfg_atr, signal_col="signal_lenient")
    # 变体2: kinetic_trail + lenient (旧基线)
    bcfg_kt = replace(BacktestConfig(), exit_mode="kinetic_trail", allow_short=True)
    results["kinetic_trail_lenient"] = run_backtest(sig, rcfg, bcfg_kt, signal_col="signal_lenient")
    # 变体3: kinetic_zero + lenient (假设C: 0号K线+3号K线动能底线)
    bcfg_kz = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True)
    results["kinetic_zero_lenient"] = run_backtest(sig, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体4: kinetic_zero + lenient + 高波动过滤 (假设D, 当前基线)
    results["kinetic_zero_filtered"] = run_backtest(sig_filtered, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体5: kinetic_zero + 高波动过滤 + ADX趋势过滤 (假设E)
    results["kinetic_zero_adx"] = run_backtest(sig_adx, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体6: kinetic_zero + 高波动过滤 + 零轴位置过滤 (假设F)
    results["kinetic_zero_dea"] = run_backtest(sig_dea, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体7: kinetic_zero + 高波动过滤 + 金叉/死叉确认窗口 (假设G, w=3)
    results["kinetic_zero_cross"] = run_backtest(sig_cross, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体8: 假设H w=5 (更宽窗口)
    results["kinetic_zero_cross5"] = run_backtest(sig_cross5, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体9: 假设H w=2 (更窄窗口)
    results["kinetic_zero_cross2"] = run_backtest(sig_cross2, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体10: 假设I 1d MACD柱体共振
    results["kinetic_zero_1dh"] = run_backtest(sig_1dh, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体11: 假设J max_hold=100 (17天)
    bcfg_kz_mh100 = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True, max_hold_bars=100)
    results["kinetic_zero_mh100"] = run_backtest(sig_cross, rcfg, bcfg_kz_mh100, signal_col="signal_lenient")
    # 变体12: 假设J max_hold=50 (8天)
    bcfg_kz_mh50 = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True, max_hold_bars=50)
    results["kinetic_zero_mh50"] = run_backtest(sig_cross, rcfg, bcfg_kz_mh50, signal_col="signal_lenient")
    # 变体13: 假设K 叠加版 (sig_cross已max_atr_pct=0.04硬过滤 + position_size_atr_pct=0.025减仓)
    bcfg_kz_size025 = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True,
                              position_size_atr_pct=0.025, position_size_low=0.5)
    results["kinetic_zero_size025"] = run_backtest(sig_cross, rcfg, bcfg_kz_size025, signal_col="signal_lenient")
    # 变体14: 假设K 纯减仓版 (sig_cross_novol无max_atr_pct过滤 + position_size_atr_pct=0.025减仓)
    results["kinetic_zero_size_pure"] = run_backtest(sig_cross_novol, rcfg, bcfg_kz_size025, signal_col="signal_lenient")
    # 变体15: 假设K 纯减仓更严 (sig_cross_novol + position_size_atr_pct=0.04, position_size_low=0.5)
    bcfg_kz_size040 = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True,
                              position_size_atr_pct=0.04, position_size_low=0.5)
    results["kinetic_zero_size_pure040"] = run_backtest(sig_cross_novol, rcfg, bcfg_kz_size040, signal_col="signal_lenient")
    # 变体16: 假设L 金叉后DIF-DEA发散强度过滤
    results["kinetic_zero_div"] = run_backtest(sig_div, rcfg, bcfg_kz, signal_col="signal_lenient")
    # 变体17: 假设M kinetic_floor_atr_mult=1.0 (更紧初始止损)
    bcfg_kz_f10 = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True,
                          kinetic_floor_atr_mult=1.0)
    results["kinetic_zero_floor10"] = run_backtest(sig_cross, rcfg, bcfg_kz_f10, signal_col="signal_lenient")
    # 变体18: 假设M kinetic_floor_atr_mult=2.0 (更松初始止损)
    bcfg_kz_f20 = replace(BacktestConfig(), exit_mode="kinetic_zero", allow_short=True,
                          kinetic_floor_atr_mult=2.0)
    results["kinetic_zero_floor20"] = run_backtest(sig_cross, rcfg, bcfg_kz_f20, signal_col="signal_lenient")

    # 记录标定后的阈值
    results["calibrated"] = {
        "price_dev_threshold": kcal.price_dev_threshold,
        "dif_zero_min_pct": kcal.dif_zero_min_pct,
    }
    results["n_rows_out"] = len(df_out)
    return results


def fmt_pct(x: float) -> str:
    return f"{x:+.2f}%"


def main():
    print("=" * 80)
    print("full_validate.py — 4h/lenient walk-forward (3标的×3时段, 9格)")
    print("=" * 80)

    kcfg_base, rcfg, bcfg, scfg, _ = from_file("/workspace/config.yaml")
    print(f"base cfg: ema_period={kcfg_base.ema_period} price_dev={kcfg_base.price_dev_threshold} "
          f"dif_zero_min_pct={kcfg_base.dif_zero_min_pct} exit={bcfg.exit_mode}")
    print(f"risk: stop_atr={rcfg.stop_atr_mult} tp_atr={rcfg.tp_atr_mult} "
          f"fee={rcfg.fee_rate} slip={rcfg.slippage}")
    print()

    fetcher = DataFetcher()
    all_data = {}
    for sym in SYMBOLS:
        all_data[sym] = fetch_symbol(sym, fetcher)
        print(f"  {sym}: 4h={len(all_data[sym]['4h'])} 1d={len(all_data[sym]['1d'])}")
    print()

    # 跑 9 格
    grid_results = []
    for sym in SYMBOLS:
        for period in PERIODS:
            label = period[0]
            t0 = time.time()
            r = run_one_grid(sym, period, all_data[sym], kcfg_base, rcfg, scfg)
            dt = time.time() - t0
            if "error" in r:
                print(f"[{sym} {label}] ERROR: {r['error']}")
                continue
            grid_results.append({"symbol": sym, "period": label, **r})
            line = (f"[{sym} {label}]  "
                    f"atr_spec: net={fmt_pct(r['atr_spec_lenient']['net_pct'])} "
                    f"sharpe={r['atr_spec_lenient']['sharpe']:.2f} n={r['atr_spec_lenient']['n_trades']}  |  "
                    f"kt_len: net={fmt_pct(r['kinetic_trail_lenient']['net_pct'])} "
                    f"sharpe={r['kinetic_trail_lenient']['sharpe']:.2f} n={r['kinetic_trail_lenient']['n_trades']}  |  "
                    f"kt_zero: net={fmt_pct(r['kinetic_zero_lenient']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_lenient']['sharpe']:.2f} n={r['kinetic_zero_lenient']['n_trades']}  |  "
                    f"kt_filt: net={fmt_pct(r['kinetic_zero_filtered']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_filtered']['sharpe']:.2f} n={r['kinetic_zero_filtered']['n_trades']}  |  "
                    f"kt_adx: net={fmt_pct(r['kinetic_zero_adx']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_adx']['sharpe']:.2f} n={r['kinetic_zero_adx']['n_trades']}  |  "
                    f"kt_dea: net={fmt_pct(r['kinetic_zero_dea']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_dea']['sharpe']:.2f} n={r['kinetic_zero_dea']['n_trades']}  |  "
                    f"kt_cross: net={fmt_pct(r['kinetic_zero_cross']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_cross']['sharpe']:.2f} n={r['kinetic_zero_cross']['n_trades']}  |  "
                    f"kt_x5: net={fmt_pct(r['kinetic_zero_cross5']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_cross5']['sharpe']:.2f} n={r['kinetic_zero_cross5']['n_trades']}  |  "
                    f"kt_x2: net={fmt_pct(r['kinetic_zero_cross2']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_cross2']['sharpe']:.2f} n={r['kinetic_zero_cross2']['n_trades']}  |  "
                    f"kt_1dh: net={fmt_pct(r['kinetic_zero_1dh']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_1dh']['sharpe']:.2f} n={r['kinetic_zero_1dh']['n_trades']}  |  "
                    f"kt_mh100: net={fmt_pct(r['kinetic_zero_mh100']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_mh100']['sharpe']:.2f} n={r['kinetic_zero_mh100']['n_trades']}  |  "
                    f"kt_mh50: net={fmt_pct(r['kinetic_zero_mh50']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_mh50']['sharpe']:.2f} n={r['kinetic_zero_mh50']['n_trades']}  |  "
                    f"kt_sz025: net={fmt_pct(r['kinetic_zero_size025']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_size025']['sharpe']:.2f} n={r['kinetic_zero_size025']['n_trades']}  |  "
                    f"kt_szpure: net={fmt_pct(r['kinetic_zero_size_pure']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_size_pure']['sharpe']:.2f} n={r['kinetic_zero_size_pure']['n_trades']}  |  "
                    f"kt_szpure040: net={fmt_pct(r['kinetic_zero_size_pure040']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_size_pure040']['sharpe']:.2f} n={r['kinetic_zero_size_pure040']['n_trades']}  |  "
                    f"kt_div: net={fmt_pct(r['kinetic_zero_div']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_div']['sharpe']:.2f} n={r['kinetic_zero_div']['n_trades']}  |  "
                    f"kt_f10: net={fmt_pct(r['kinetic_zero_floor10']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_floor10']['sharpe']:.2f} n={r['kinetic_zero_floor10']['n_trades']}  |  "
                    f"kt_f20: net={fmt_pct(r['kinetic_zero_floor20']['net_pct'])} "
                    f"sharpe={r['kinetic_zero_floor20']['sharpe']:.2f} n={r['kinetic_zero_floor20']['n_trades']}  "
                    f"({dt:.1f}s)")
            print(line)

    if not grid_results:
        print("NO VALID GRIDS")
        return

    # 汇总
    print("\n" + "=" * 80)
    print("9格汇总 (mean)")
    print("=" * 80)
    def agg(key, metric):
        vals = [g[key][metric] for g in grid_results if key in g and isinstance(g[key], dict)]
        return float(np.mean(vals)) if vals else float("nan")
    def n_pos(key):
        return sum(1 for g in grid_results if key in g and g[key]["net_pct"] > 0)

    summary = {
        "atr_spec_lenient": {
            "mean_net": agg("atr_spec_lenient", "net_pct"),
            "mean_sharpe": agg("atr_spec_lenient", "sharpe"),
            "pos": n_pos("atr_spec_lenient"),
        },
        "kinetic_trail_lenient": {
            "mean_net": agg("kinetic_trail_lenient", "net_pct"),
            "mean_sharpe": agg("kinetic_trail_lenient", "sharpe"),
            "pos": n_pos("kinetic_trail_lenient"),
        },
        "kinetic_zero_lenient": {
            "mean_net": agg("kinetic_zero_lenient", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_lenient", "sharpe"),
            "pos": n_pos("kinetic_zero_lenient"),
        },
        "kinetic_zero_filtered": {
            "mean_net": agg("kinetic_zero_filtered", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_filtered", "sharpe"),
            "pos": n_pos("kinetic_zero_filtered"),
        },
        "kinetic_zero_adx": {
            "mean_net": agg("kinetic_zero_adx", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_adx", "sharpe"),
            "pos": n_pos("kinetic_zero_adx"),
        },
        "kinetic_zero_dea": {
            "mean_net": agg("kinetic_zero_dea", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_dea", "sharpe"),
            "pos": n_pos("kinetic_zero_dea"),
        },
        "kinetic_zero_cross": {
            "mean_net": agg("kinetic_zero_cross", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_cross", "sharpe"),
            "pos": n_pos("kinetic_zero_cross"),
        },
        "kinetic_zero_cross5": {
            "mean_net": agg("kinetic_zero_cross5", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_cross5", "sharpe"),
            "pos": n_pos("kinetic_zero_cross5"),
        },
        "kinetic_zero_cross2": {
            "mean_net": agg("kinetic_zero_cross2", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_cross2", "sharpe"),
            "pos": n_pos("kinetic_zero_cross2"),
        },
        "kinetic_zero_1dh": {
            "mean_net": agg("kinetic_zero_1dh", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_1dh", "sharpe"),
            "pos": n_pos("kinetic_zero_1dh"),
        },
        "kinetic_zero_mh100": {
            "mean_net": agg("kinetic_zero_mh100", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_mh100", "sharpe"),
            "pos": n_pos("kinetic_zero_mh100"),
        },
        "kinetic_zero_mh50": {
            "mean_net": agg("kinetic_zero_mh50", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_mh50", "sharpe"),
            "pos": n_pos("kinetic_zero_mh50"),
        },
        "kinetic_zero_size025": {
            "mean_net": agg("kinetic_zero_size025", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_size025", "sharpe"),
            "pos": n_pos("kinetic_zero_size025"),
        },
        "kinetic_zero_size_pure": {
            "mean_net": agg("kinetic_zero_size_pure", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_size_pure", "sharpe"),
            "pos": n_pos("kinetic_zero_size_pure"),
        },
        "kinetic_zero_size_pure040": {
            "mean_net": agg("kinetic_zero_size_pure040", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_size_pure040", "sharpe"),
            "pos": n_pos("kinetic_zero_size_pure040"),
        },
        "kinetic_zero_div": {
            "mean_net": agg("kinetic_zero_div", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_div", "sharpe"),
            "pos": n_pos("kinetic_zero_div"),
        },
        "kinetic_zero_floor10": {
            "mean_net": agg("kinetic_zero_floor10", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_floor10", "sharpe"),
            "pos": n_pos("kinetic_zero_floor10"),
        },
        "kinetic_zero_floor20": {
            "mean_net": agg("kinetic_zero_floor20", "net_pct"),
            "mean_sharpe": agg("kinetic_zero_floor20", "sharpe"),
            "pos": n_pos("kinetic_zero_floor20"),
        },
    }
    for k, v in summary.items():
        print(f"  {k:30s}  mean_net={v['mean_net']:+.2f}%  mean_sharpe={v['mean_sharpe']:.3f}  pos={v['pos']}/9")
    print()
    print(f"baseline reference: kinetic_trail 9格平均净+4.22% sharpe0.48 6/9正")
    print(f"target:            净≥10% 且 sharpe≥1.0  → 达标转监控")

    # 保存 detail 到 csv
    rows = []
    for g in grid_results:
        for key in ["atr_spec_lenient", "kinetic_trail_lenient", "kinetic_zero_lenient", "kinetic_zero_filtered", "kinetic_zero_adx", "kinetic_zero_dea", "kinetic_zero_cross", "kinetic_zero_cross5", "kinetic_zero_cross2", "kinetic_zero_1dh", "kinetic_zero_mh100", "kinetic_zero_mh50", "kinetic_zero_size025", "kinetic_zero_size_pure", "kinetic_zero_size_pure040", "kinetic_zero_div", "kinetic_zero_floor10", "kinetic_zero_floor20"]:
            if key in g and isinstance(g[key], dict):
                rows.append({
                    "symbol": g["symbol"], "period": g["period"], "variant": key,
                    "net_pct": g[key]["net_pct"], "sharpe": g[key]["sharpe"],
                    "n_trades": g[key]["n_trades"], "win_rate": g[key]["win_rate"],
                    "max_dd_pct": g[key]["max_dd_pct"],
                })
    pd.DataFrame(rows).to_csv("/workspace/.cache/full_validate_result.csv", index=False)
    print(f"\ndetail saved to /workspace/.cache/full_validate_result.csv")
    print(f"summary: {summary}")


if __name__ == "__main__":
    main()
