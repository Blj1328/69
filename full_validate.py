"""Full walk-forward validation: 3 symbols × 3 slots × 2 modes.

基线: kinetic_trail 9格平均净4.22% sharpe0.48 6/9正
新假设: kinetic_0k (宋健毅0号K线+3号K线动能底线)

walk-forward:
- 2024H1 OOS: in-sample=2023H2, OOS=2024H1
- 2024H2 OOS: in-sample=2024H1, OOS=2024H2
- 2025H1 OOS: in-sample=2024H2, OOS=2025H1

每cell: 样本内calibrate_thresholds → 样本外compute_all+generate_signals+run_backtest
"""
import sys
import time
import numpy as np
import pandas as pd

from kmt.config import build_components
from kmt.indicators import compute_all, calibrate_thresholds
from kmt.signals import generate_signals
from kmt.backtest import run_backtest, BacktestConfig
from kmt.data import DataFetcher, to_ms


SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']
SLOTS = [
    # (name, in_sample_start, in_sample_end, oos_start, oos_end)
    ('2024H1', '2023-07-01', '2023-12-31', '2024-01-01', '2024-06-30'),
    ('2024H2', '2024-01-01', '2024-06-30', '2024-07-01', '2024-12-31'),
    ('2025H1', '2024-07-01', '2024-12-31', '2025-01-01', '2025-06-30'),
]
MODES = ['kinetic_trail', 'kinetic_0k']
FULL_START = '2023-05-01'   # buffer for indicator warmup
FULL_END = '2025-06-30'


def split_by_time(df, start, end):
    """按open_time切分, end inclusive (到end当天结束)."""
    s = pd.Timestamp(start, tz='UTC')
    e = pd.Timestamp(end, tz='UTC') + pd.Timedelta(days=1)
    mask = (df['open_time'] >= s) & (df['open_time'] < e)
    return df[mask].reset_index(drop=True)


def run_one_cell(df_4h_full, df_1d_full, slot, kinetic_cfg, signal_cfg, risk_cfg):
    """单cell: 样本内标定 → 样本外回测两种mode."""
    slot_name, is_s, is_e, oos_s, oos_e = slot

    # 1. in-sample: 标定阈值
    is_4h = split_by_time(df_4h_full, is_s, is_e)
    if len(is_4h) < 100:
        return None
    is_df = compute_all(is_4h, kinetic_cfg)
    cal_cfg = calibrate_thresholds(is_df, kinetic_cfg)

    # 2. OOS: 用标定后的cfg计算指标
    oos_4h = split_by_time(df_4h_full, oos_s, oos_e)
    if len(oos_4h) < 50:
        return None
    oos_df = compute_all(oos_4h, cal_cfg)

    # 3. 大级别共振 (1d, 截止OOS末)
    oos_1d = split_by_time(df_1d_full, '2023-05-01', oos_e)
    oos_df = generate_signals(oos_df, signal_cfg, tf_dfs={'1d': oos_1d}, kinetic_cfg=cal_cfg)

    # 4. 两种mode跑backtest
    results = {}
    for mode in MODES:
        bt_cfg = BacktestConfig(exit_mode=mode)
        bt = run_backtest(oos_df, bt_cfg, risk_cfg)
        results[mode] = bt
    return results


def main():
    cfg = build_components('/workspace/config.yaml')
    kinetic_cfg = cfg['kinetic']
    signal_cfg = cfg['signal']
    risk_cfg = cfg['risk']

    fetcher = DataFetcher()
    print(f'Fetching data {FULL_START} → {FULL_END} ...')
    data = {}
    for sym in SYMBOLS:
        t0 = time.time()
        df_4h = fetcher.fetch_klines(sym, '4h', to_ms(FULL_START), to_ms(FULL_END))
        df_1d = fetcher.fetch_klines(sym, '1d', to_ms(FULL_START), to_ms(FULL_END))
        print(f'  {sym}: 4h={len(df_4h)} bars, 1d={len(df_1d)} bars ({time.time()-t0:.1f}s)')
        data[sym] = (df_4h, df_1d)

    print('\nRunning 9 cells × 2 modes walk-forward...')
    print('-' * 90)
    all_results = {}
    for sym in SYMBOLS:
        df_4h, df_1d = data[sym]
        for slot in SLOTS:
            r = run_one_cell(df_4h, df_1d, slot, kinetic_cfg, signal_cfg, risk_cfg)
            if r is None:
                print(f'  {sym:8s} {slot[0]}: SKIPPED (insufficient data)')
                continue
            all_results[(sym, slot[0])] = r
            line = f'  {sym:8s} {slot[0]} '
            for mode in MODES:
                bt = r[mode]
                line += f' | {mode:14s}: ret={bt["total_return_pct"]:+6.2f}% shr={bt["sharpe"]:+5.2f} n={bt["n_trades"]:3d} win={bt["win_rate"]:4.0f}%'
            print(line)

    print('\n' + '=' * 90)
    print(f'{"Mode":25s} {"avg_ret%":>10s} {"avg_sharpe":>11s} {"pos_cells":>10s} {"avg_trades":>11s} {"avg_dd%":>9s}')
    print('-' * 90)
    summary = {}
    for mode in MODES:
        cells = [r[mode] for r in all_results.values()]
        if not cells:
            continue
        rets = [c['total_return_pct'] for c in cells]
        shrs = [c['sharpe'] for c in cells]
        trades = [c['n_trades'] for c in cells]
        dds = [c['max_dd_pct'] for c in cells]
        pos = sum(1 for r in rets if r > 0)
        summary[mode] = {
            'avg_ret': float(np.mean(rets)),
            'avg_sharpe': float(np.mean(shrs)),
            'pos_cells': pos,
            'n_cells': len(cells),
            'avg_trades': float(np.mean(trades)),
            'avg_dd': float(np.mean(dds)),
            'rets': rets,
            'shrs': shrs,
        }
        print(f'{mode:25s} {np.mean(rets):+10.2f} {np.mean(shrs):+11.2f} {pos:>3d}/{len(cells):<6d} {np.mean(trades):+11.1f} {np.mean(dds):+9.1f}')

    # 对比基线
    print('\n' + '=' * 90)
    base = summary.get('kinetic_trail')
    new = summary.get('kinetic_0k')
    if base and new:
        print(f'基线 kinetic_trail: 净{base["avg_ret"]:+.2f}% sharpe{base["avg_sharpe"]:+.2f} 正{base["pos_cells"]}/{base["n_cells"]}')
        print(f'新假设 kinetic_0k : 净{new["avg_ret"]:+.2f}% sharpe{new["avg_sharpe"]:+.2f} 正{new["pos_cells"]}/{new["n_cells"]}')
        better = (new['avg_ret'] > base['avg_ret']) and (new['avg_sharpe'] > base['avg_sharpe'])
        ret_diff = new['avg_ret'] - base['avg_ret']
        shr_diff = new['avg_sharpe'] - base['avg_sharpe']
        print(f'差异: 净{ret_diff:+.2f}pp sharpe{shr_diff:+.2f}')
        print(f'决策: {"保留(净>4.22%且sharpe>0.48)" if (new["avg_ret"]>4.22 and new["avg_sharpe"]>0.48 and better) else "回滚"}')

    # 保存详细数据
    print('\n详细数据 (per cell):')
    for (sym, slot_name), r in all_results.items():
        for mode in MODES:
            bt = r[mode]
            print(f'  {sym:8s} {slot_name} {mode:14s}: ret={bt["total_return_pct"]:+7.2f}% sharpe={bt["sharpe"]:+5.2f} trades={bt["n_trades"]:3d} win={bt["win_rate"]:.0f}% dd={bt["max_dd_pct"]:.1f}%')

    return all_results, summary


if __name__ == '__main__':
    main()
