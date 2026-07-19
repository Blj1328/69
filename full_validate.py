"""full_validate.py - walk-forward 验证 (4h/lenient, 3标的 × 3时段)。

每时段样本内前6月 calibrate_thresholds 标定 → 样本外测试。
对比 exit_mode: atr_spec / kinetic_trail (基线) / kinetic_3bar (本轮假设)。

9格 = 3标的(BTC/ETH/SOL) × 3时段(2024H1/2024H2/2025H1)
基线参照: kinetic_trail 9格平均净4.22% sharpe0.48 6/9正
"""
from __future__ import annotations
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")

from kmt.data import fetch_ohlcv
from kmt.indicators import KineticConfig, compute_all, calibrate_thresholds
from kmt.signals import generate, SignalConfig
from kmt.risk import RiskConfig
from kmt.backtest import BacktestConfig, run_backtest
from kmt.config import load_yaml, build_components


ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

# (test_period_name, test_start, test_end, insample_start, insample_end)
PERIODS = [
    ("2024H1", "2024-01-01", "2024-06-30", "2023-07-01", "2023-12-31"),
    ("2024H2", "2024-07-01", "2024-12-31", "2024-01-01", "2024-06-30"),
    ("2025H1", "2025-01-01", "2025-06-30", "2024-07-01", "2024-12-31"),
]

EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_3bar"]


def fetch_4h(symbol: str, start: str, end: str) -> pd.DataFrame:
    return fetch_ohlcv(symbol, "4h", start, end, use_cache=True)


def fetch_1d(symbol: str, start: str, end: str) -> pd.DataFrame:
    return fetch_ohlcv(symbol, "1d", start, end, use_cache=True)


def run_one_cell(symbol: str, period: tuple, kcfg_base: KineticConfig,
                 rcfg: RiskConfig, signal_col: str = "signal_lenient") -> dict:
    pname, test_start, test_end, ins_start, ins_end = period

    # 抓数据 (test 期间需要稍微往前拉一点以预热 EMA52/MACD)
    # 4h: 拉前 60 天作预热
    warmup_4h_start = (pd.Timestamp(test_start, tz="UTC") - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    df_4h_test = fetch_4h(symbol, warmup_4h_start, test_end)
    df_4h_insample = fetch_4h(symbol, ins_start, ins_end)
    # 1d: 拉前 60 天作预热
    warmup_1d_start = (pd.Timestamp(test_start, tz="UTC") - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    df_1d_test = fetch_1d(symbol, warmup_1d_start, test_end)

    if df_4h_test.empty or df_1d_test.empty:
        return {"error": f"data empty for {symbol} {pname}"}

    # ---- 1) 样本内标定 ----
    kcfg_cal = kcfg_base
    if not df_4h_insample.empty:
        # 先用默认 cfg 计算一次拿 price_dev/dif_norm
        ins_computed = compute_all(df_4h_insample, kcfg_base, higher_tf_df=None)
        kcfg_cal = calibrate_thresholds(ins_computed, kcfg_base)

    # ---- 2) 样本外: 生成信号 (用 1d 共振, 防前视) ----
    df_test = generate(df_4h_test, kcfg_cal, higher_tf_df=df_1d_test, scfg=SignalConfig())
    df_test["atr"] = df_test["atr"].ffill().fillna(0.0)

    # 截取 test 期间 (用 close_time 过滤)
    test_start_ts = pd.Timestamp(test_start, tz="UTC")
    test_end_ts = pd.Timestamp(test_end, tz="UTC")
    mask = (df_test.index >= test_start_ts) & (df_test.index <= test_end_ts)
    df_test_period = df_test[mask]

    # ---- 3) 三种 exit_mode 回测 ----
    results = {}
    for mode in EXIT_MODES:
        bcfg = BacktestConfig(exit_mode=mode)
        try:
            res = run_backtest(df_test_period, rcfg, bcfg, signal_col=signal_col)
            results[mode] = res["stats"]
        except Exception as e:
            results[mode] = {"error": str(e), "n_trades": 0, "net_return": 0.0, "sharpe": 0.0,
                             "win_rate": 0.0, "max_dd": 0.0, "avg_hold": 0.0}

    return {
        "symbol": symbol,
        "period": pname,
        "n_bars_test": len(df_test_period),
        "kcfg_cal": {
            "price_dev_threshold_cal": kcfg_cal.price_dev_threshold_cal,
            "dif_zero_min_pct_cal": kcfg_cal.dif_zero_min_pct_cal,
        },
        "results": results,
    }


def main():
    cfg = load_yaml()
    kcfg, rcfg, bcfg, scfg, meta = build_components(cfg)
    print(f"=== KMT Walk-Forward Validation ===")
    print(f"main_interval={meta.get('main_interval')} signal=lenient assets={ASSETS}")
    print(f"exit_modes={EXIT_MODES}")
    print(f"baseline: kinetic_trail 9格平均净4.22% sharpe0.48 6/9正")
    print()

    all_cells = []
    for symbol in ASSETS:
        for period in PERIODS:
            print(f"[run] {symbol} {period[0]} ...", flush=True)
            t0 = time.time()
            cell = run_one_cell(symbol, period, kcfg, rcfg, signal_col="signal_lenient")
            dt = time.time() - t0
            if "error" in cell:
                print(f"  ERROR: {cell['error']}")
                continue
            print(f"  done in {dt:.1f}s | n_bars_test={cell['n_bars_test']}")
            for mode in EXIT_MODES:
                r = cell["results"].get(mode, {})
                if "error" in r:
                    print(f"    {mode:15s} ERROR: {r['error']}")
                else:
                    print(f"    {mode:15s} n={r['n_trades']:3d} net={r['net_return']*100:7.2f}% sharpe={r['sharpe']:.3f} win={r['win_rate']*100:.1f}% maxdd={r['max_dd']*100:.2f}% avg_hold={r['avg_hold']:.1f}")
            all_cells.append(cell)
            print()

    # ---- 汇总 ----
    print("=" * 80)
    print("=== SUMMARY (9 cells: 3 assets × 3 periods) ===")
    print("=" * 80)
    print(f"{'asset':<8} {'period':<8} | ", end="")
    for mode in EXIT_MODES:
        print(f"{mode:>20}", end=" | ")
    print()
    print(f"{'':8} {'':8} | ", end="")
    for mode in EXIT_MODES:
        print(f"{'net% / sharpe / win%':>20}", end=" | ")
    print()
    print("-" * 100)

    mode_stats = {mode: {"net": [], "sharpe": [], "win": [], "pos": 0} for mode in EXIT_MODES}
    for cell in all_cells:
        sym = cell["symbol"]
        per = cell["period"]
        print(f"{sym:<8} {per:<8} | ", end="")
        for mode in EXIT_MODES:
            r = cell["results"].get(mode, {})
            if "error" in r or r.get("n_trades", 0) == 0:
                print(f"{'-- / -- / --':>20}", end=" | ")
            else:
                net = r["net_return"] * 100
                sh = r["sharpe"]
                wr = r["win_rate"] * 100
                print(f"{f'{net:6.2f}% / {sh:.2f} / {wr:.0f}%':>20}", end=" | ")
                mode_stats[mode]["net"].append(net)
                mode_stats[mode]["sharpe"].append(sh)
                mode_stats[mode]["win"].append(wr)
                if net > 0:
                    mode_stats[mode]["pos"] += 1
        print()

    print("-" * 100)
    print(f"{'AVG':<8} {'9格':<8} | ", end="")
    for mode in EXIT_MODES:
        s = mode_stats[mode]
        if s["net"]:
            avg_net = np.mean(s["net"])
            avg_sh = np.mean(s["sharpe"])
            n_pos = s["pos"]
            n_total = len(s["net"])
            print(f"{f'{avg_net:6.2f}% / {avg_sh:.2f} / {n_pos}/{n_total}正':>20}", end=" | ")
        else:
            print(f"{'no data':>20}", end=" | ")
    print()

    # 决策
    print()
    base_net = np.mean(mode_stats["kinetic_trail"]["net"]) if mode_stats["kinetic_trail"]["net"] else 0.0
    base_sh = np.mean(mode_stats["kinetic_trail"]["sharpe"]) if mode_stats["kinetic_trail"]["sharpe"] else 0.0
    new_net = np.mean(mode_stats["kinetic_3bar"]["net"]) if mode_stats["kinetic_3bar"]["net"] else 0.0
    new_sh = np.mean(mode_stats["kinetic_3bar"]["sharpe"]) if mode_stats["kinetic_3bar"]["sharpe"] else 0.0
    print(f"基线 kinetic_trail:  平均净 {base_net:.2f}% sharpe {base_sh:.3f}")
    print(f"假设 kinetic_3bar :  平均净 {new_net:.2f}% sharpe {new_sh:.3f}")
    if new_net > base_net and new_sh > base_sh:
        print(f"决策: 保留 kinetic_3bar (净>基线且sharpe>基线)")
    else:
        print(f"决策: 回滚 (假设未优于基线)")
    if new_net >= 10.0 and new_sh >= 1.0:
        print(f"*** 已达标转监控 *** (净≥10% 且 sharpe≥1.0)")


if __name__ == "__main__":
    main()
