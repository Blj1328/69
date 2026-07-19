# KMT 迭代日志

## 环境与基线说明

- 环境: /workspace/kmt/ 完整 spec-compliant 重建(环境已回滚,从零重建)
- 重建后烟雾测试: `apply_cost` round-trip = 0.3100% ✓
- 9格 = 3标的(BTC/ETH/SOL) × 3时段(2024H1/2024H2/2025H1),每时段前6月样本内 `calibrate_thresholds` 标定 → 后6月样本外测试
- 数据: Binance 公共 API (api.binance.com 主,data-api.binance.vision fallback),4h 主周期 + 1d 共振

### 重建后新基线(对比基准)
| exit_mode | avg_net | avg_sharpe | positive |
|---|---|---|---|
| atr_spec | 4.49% | 0.33 | 6/9 |
| **kinetic_trail (基线)** | **16.66%** | **0.91** | **7/9** |

> 注: 重建后基线 kinetic_trail = 16.66%/0.91/7-9,显著优于 spec 描述的旧基线 4.22%/0.48/6-9。差异主要来自 `_kinetic_baseline` 的具体实现(EMA52 - sign(DIF)*(|DIF|*0.5 + ATR*0.2))。后续假设对比以**新基线 16.66%/0.91** 为参照。目标: 净≥10% 且 sharpe≥1.0 达标转监控 —— 当前 net 已达标,sharpe 还差 0.09。

---

### 2026-07-19 12:00 第1轮

- **搜索发现**: 通过 WebSearch 找到 K线动能理论核心实战方法 —— "0号K线 / 3号K线 动能底线":在单边趋势中出现最高价不创新高(多头)/最低价不创新低(空头)的 K 线标记为0号,往前数3根,3号K线最低价(多头)/最高价(空头)即为动能底线,跌破/突破即离场/进场。这是水平线版,与我现有 `_kinetic_baseline` 的 EMA52-offset 动态均线版不同。来源: 55188、toutiao "动能交易模型"、fupanwang 等。
- **假设 (H1 = kinetic_0bar)**: 用真正的 0号K线/3号K线水平底线替代 EMA52-offset trail。当 HIST 转向(`turn_dir != 0`,即新0号K线触发)时,把 stop 更新为最近4根K线极值 `min(lows[i-3:i+1])` 多头 / `max(highs[i-3:i+1])` 空头,只往收紧方向移。初始 stop = 信号 bar 前3根极值。预期: trail 更精确跟随动能,降低中段回吐,提升 sharpe。
- **改动**: `kmt/backtest.py` 加 `kinetic_0bar` exit_mode —— entry 阶段从 `lows/highs[sig_j-3:sig_j+1]` 取极值作为 init_stop;持仓中 `turn_dirs[i] != 0` 时更新 stop(只收紧)。无固定 TP。其他文件不动。
- **验证结果**: 9格平均净 7.40% sharpe 0.26 正 7/9 (对比基线 kinetic_trail 16.66%/0.91/7-9)
  - 明细: BTC 2024H1 33.69%/1.78, ETH 2024H1 4.67%/0.55, SOL 2024H1 3.69%/0.38, BTC 2024H2 -7.55%/-1.24, ETH 2024H2 10.77%/0.77, SOL 2024H2 -13.78%/-2.91, BTC 2025H1 19.11%/1.62, ETH 2025H1 4.35%/0.51, SOL 2025H1 11.65%/0.83
  - win_rate 普遍 17-33%(基线 27-62%),频繁被打损
- **决策**: 回滚。净 7.40% < 基线 16.66%,sharpe 0.26 < 0.91,均不达标。原因: 0号K线水平 trail 在大波动标的(SOL)上过紧,趋势中段被频繁震出(SOL 2024H1 从 59.13% 跌到 3.69%)。EMA52-offset 动态均线 trail 反而因为"漂浮"特性让趋势奔跑,更适合加密 4h。kinetic_0bar 代码保留作为可选 exit_mode,不作为基线。
- **下一步**: 第2轮换方向 —— 入场时机细化。基线 sharpe 0.91 偏低的核心可能是入场质量不均(lenient 信号过宽)。考虑加 DIF 穿 DEA 时机过滤(仅在水上金叉/水下死叉触发,过滤水下的弱反弹信号),或基于 HIST 柱体斜率(连续3根 HIST 同向放大)做入场增强。一个假设,真抓实干。
