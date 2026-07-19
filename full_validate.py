"""Walk-forward validation: 3 symbols x 3 segments x {atr_spec, kinetic_trail, kinetic_zero}.

Walk-forward design (1.5y out-of-sample total):
  Segment 1: train=2023H2  test=2024H1
  Segment 2: train=2024H1  test=2024H2
  Segment 3: train=2024H2  test=2025H1

For each (symbol, segment, exit_mode):
  1. Fetch 4h main + 1d htf with 60-day buffer for indicator warmup
  2. Compute indicators once on full main (continuous)
  3. Calibrate price_dev_threshold / dif_zero_min_pct on train portion (in-sample)
  4. Generate signals on full main with calibrated cfg
  5. Backtest on test portion only (out-of-sample)
  6. Apply round-trip cost 0.31% per trade (entry + exit)

Look-ahead safe:
  - Signal at bar i close -> entry at bar i+1 open (pending_signal in backtest.py)
  - Higher-TF concordance aligned by close_time <= main open_time (np.searchsorted)
  - Calibration uses train data only; thresholds applied to test data
"""
import sys
import time
import pandas as pd
import numpy as np

sys.path.insert(0, "/workspace")

from kmt.config import build_components
from kmt.data import DataFetcher
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import backtest, BacktestConfig
from kmt.risk import RiskConfig

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SEGMENTS = [
    ("2024H1", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("2025H1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
]
EXIT_MODES = ["atr_spec", "kinetic_trail", "kinetic_zero"]
BUFFER_DAYS = 60

_DATA_CACHE = {}


def fetch_data(symbol, start, end, fetcher):
    """Fetch 4h main + 1d htf with buffer for warmup. Cached by (symbol, start, end)."""
    key = (symbol, start, end)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    buffer_start = (pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=BUFFER_DAYS)).strftime("%Y-%m-%d")
    main = fetcher.fetch_range(symbol, "4h", buffer_start, end)
    htf = fetcher.fetch_range(symbol, "1d", buffer_start, end)
    _DATA_CACHE[key] = (main, htf)
    return main, htf


def run_one(symbol, seg_name, train_start, train_end, test_start, test_end,
            exit_mode, fetcher, default_kinetic_cfg, risk_cfg, bt_cfg_dict):
    """Run one (symbol, segment, exit_mode) cell."""
    # Fetch data spanning train + test + buffer
    main, htf = fetch_data(symbol, train_start, test_end, fetcher)
    if main.empty or len(htf) < 30:
        return None

    train_start_ts = pd.Timestamp(train_start, tz="UTC")
    train_end_ts = pd.Timestamp(train_end, tz="UTC")
    test_start_ts = pd.Timestamp(test_start, tz="UTC")
    test_end_ts = pd.Timestamp(test_end, tz="UTC") + pd.Timedelta(days=1)

    # Compute indicators on full main (with buffer); signals use default cfg first
    main_ind, htf_ind = generate_signals(main.copy(), {"1d": htf.copy()}, default_kinetic_cfg)

    # Calibrate thresholds on train portion (in-sample)
    train_mask = (main_ind["open_time"] >= train_start_ts) & (main_ind["open_time"] <= train_end_ts)
    train_df = main_ind[train_mask]
    if len(train_df) < 100:
        return None
    calibrated_cfg = calibrate_thresholds(train_df, default_kinetic_cfg)

    # Re-generate signals with calibrated cfg (indicators are recomputed but idempotent;
    # zero_axis_pattern uses calibrated thresholds)
    main_cal, _ = generate_signals(main.copy(), {"1d": htf.copy()}, calibrated_cfg)

    # Out-of-sample test portion
    test_mask = (main_cal["open_time"] >= test_start_ts) & (main_cal["open_time"] <= test_end_ts)
    test_df = main_cal[test_mask].reset_index(drop=True)
    if len(test_df) < 50:
        return None

    bt_obj = BacktestConfig(
        exit_mode=exit_mode,
        initial_capital=bt_cfg_dict["initial_capital"],
        position_pct=bt_cfg_dict["position_pct"],
    )
    result = backtest(test_df, "signal_lenient", risk_cfg, bt_obj)

    return {
        "symbol": symbol,
        "segment": seg_name,
        "exit_mode": exit_mode,
        "n_trades": result["n_trades"],
        "net_pct": result["net_return_pct"],
        "sharpe": result["sharpe"],
        "win_rate": result["win_rate"],
        "calibrated_pdt": calibrated_cfg.price_dev_threshold,
        "calibrated_dzmp": calibrated_cfg.dif_zero_min_pct,
    }


def main():
    fetcher = DataFetcher()
    kinetic_cfg, risk_cfg, bt_cfg_dict, main_cfg = build_components("/workspace/config.yaml")
    print(f"config: main_interval={main_cfg['main_interval']} symbols={main_cfg['symbols']}")
    print(f"risk: stop={risk_cfg.stop_atr_mult}ATR tp={risk_cfg.tp_atr_mult}ATR fee={risk_cfg.fee_rate} slip={risk_cfg.slippage}")
    print(f"kinetic: ema={kinetic_cfg.ema_period} pdt={kinetic_cfg.price_dev_threshold} dzmp={kinetic_cfg.dif_zero_min_pct} "
          f"mtw={kinetic_cfg.macd_turn_window} exh={kinetic_cfg.exh_window} zklb={kinetic_cfg.zero_k_lookback} zkcb={kinetic_cfg.zero_k_confirm_bars}")
    print(f"exit_modes: {EXIT_MODES}")
    print()

    all_results = []
    for symbol in SYMBOLS:
        for seg_name, tr_s, tr_e, te_s, te_e in SEGMENTS:
            for exit_mode in EXIT_MODES:
                t0 = time.time()
                r = run_one(symbol, seg_name, tr_s, tr_e, te_s, te_e,
                            exit_mode, fetcher, kinetic_cfg, risk_cfg, bt_cfg_dict)
                dt = time.time() - t0
                if r:
                    all_results.append(r)
                    print(f"[{symbol} {seg_name} {exit_mode:14s}] n={r['n_trades']:3d} "
                          f"net={r['net_pct']:7.2f}% sharpe={r['sharpe']:5.2f} win={r['win_rate']:.2f} "
                          f"({dt:.1f}s)", flush=True)
                else:
                    print(f"[{symbol} {seg_name} {exit_mode:14s}] SKIP (insufficient data) ({dt:.1f}s)", flush=True)

    if not all_results:
        print("\nNo results.")
        return

    df = pd.DataFrame(all_results)
    print("\n=== SUMMARY (9 cells per mode) ===")
    print(f"{'mode':14s} {'avg_net':>9s} {'avg_sharpe':>10s} {'pos':>6s} {'avg_n':>7s} {'avg_win':>8s}")
    for mode in EXIT_MODES:
        sub = df[df["exit_mode"] == mode]
        if sub.empty:
            continue
        avg_net = sub["net_pct"].mean()
        avg_sharpe = sub["sharpe"].mean()
        n_pos = int((sub["net_pct"] > 0).sum())
        avg_n = sub["n_trades"].mean()
        avg_win = sub["win_rate"].mean()
        marker = "  <- baseline" if mode == "kinetic_trail" else ""
        print(f"{mode:14s} {avg_net:8.2f}% {avg_sharpe:10.2f} {n_pos:>3d}/9 {avg_n:7.1f} {avg_win:8.2f}{marker}")

    # Per-segment breakdown
    print("\n=== PER-SEGMENT ===")
    for seg_name, _, _, _, _ in SEGMENTS:
        print(f"\n[{seg_name}]")
        for mode in EXIT_MODES:
            sub = df[(df["segment"] == seg_name) & (df["exit_mode"] == mode)]
            if sub.empty:
                continue
            for _, row in sub.iterrows():
                print(f"  {mode:14s} {row['symbol']:8s} n={int(row['n_trades']):3d} "
                      f"net={row['net_pct']:7.2f}% sharpe={row['sharpe']:5.2f}")

    # Save
    df.to_csv("/workspace/full_validate_results.csv", index=False)
    print(f"\nResults saved to /workspace/full_validate_results.csv ({len(df)} rows)")

    # Decision hint
    base = df[df["exit_mode"] == "kinetic_trail"]
    new = df[df["exit_mode"] == "kinetic_zero"]
    if not base.empty and not new.empty:
        bn, bs = base["net_pct"].mean(), base["sharpe"].mean()
        nn, ns = new["net_pct"].mean(), new["sharpe"].mean()
        print(f"\nDecision: kinetic_zero vs kinetic_trail")
        print(f"  net:    {nn:.2f}% vs {bn:.2f}%  -> {'KEEP' if nn > bn else 'ROLLBACK'}")
        print(f"  sharpe: {ns:.2f}  vs {bs:.2f}   -> {'KEEP' if ns > bs else 'ROLLBACK'}")
        print(f"  vs historical 4.22%/0.48: net {'PASS' if nn > 4.22 else 'FAIL'}, sharpe {'PASS' if ns > 0.48 else 'FAIL'}")


if __name__ == "__main__":
    main()
