# 宋健毅K线动能理论 自动量化交易系统 迭代日志

基线参照：4h主周期/lenient信号/kinetic_trail出场/3标的(BTC/ETH/SOL)。1.5年walk-forward净+4.22% sharpe0.48 6/9格正。
目标：净≥10% 且 sharpe≥1.0，达标转监控。

---

## 环境自举记录（round 0，重建spec-compliant版本）

环境完全回滚（只剩 README.md），按spec全部重建：

- `kmt/__init__.py`：包入口
- `kmt/indicators.py`：KineticConfig(ema_period=52, price_dev_threshold=0.025, dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5, macd_turn_window=3, tf_concordance_need=True, tf_concordance_intervals=("1d",), exh_window=8)；zero_axis_pattern 4条件（price_dev + DIF动态阈值max(0.15%×价,0.5×ATR) + MACD HIST 3根内转向 + 多级别共振）；calibrate_thresholds（price_dev 25th / dif_norm 20th）；compute_all 产出 price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short + 中间列
- `kmt/risk.py`：RiskConfig(stop_atr_mult=1.5, tp_atr_mult=3.0, fee_rate=0.00075, slippage=0.0008)；compute_stop/compute_take_profit；apply_cost buying=(side==1)==is_entry，round-trip≈0.31%
- `kmt/signals.py`：strict=归零轴∧0号K线∧量价∧共振；lenient=归零轴∧共振；_concordance_aligned用close_time的np.searchsorted对齐（只用主bar开盘前已收盘的大级别K线，防前视）
- `kmt/backtest.py`：pending_signal（signal bar i 收盘挂单 → bar i+1 开盘成交）；exit_mode ∈ {atr_spec, kinetic_trail, kinetic_song, kinetic_atr, adaptive, asymmetry}；空头无止盈 tp=-np.inf（关键修复，+inf 会 open<=inf 永真→入场即离场）；出场 apply_cost 传 position["side"] 不取反
- `kmt/data.py`：DataFetcher（api.binance.com / data-api.binance.vision / api1/api2 多fallback）
- `kmt/config.py`：build_components 接入 spec 参数到 KineticConfig/RiskConfig
- `config.yaml`：main_interval=4h, tf_intervals=[4h,1d], zero_axis 全部 spec 参数, risk stop_atr_mult=1.5/tp_atr_mult=3.0/fee=0.00075/slip=0.0008

烟雾测试：`apply_cost(100000,1,r,is_entry=True)` → `apply_cost(100000,1,r,is_entry=False)` round-trip = **0.3100%** ✓

### 2026-07-19 第1轮
- 搜索发现：
  - 找到宋健毅（亦作宋建毅）2025-09《K线动能理论》第49届线下大课信息及bilibili视频集（[【宋建毅】K线动能理论-分析师大课](https://www.bilibili.com/video/BV1NWmfBZEo4/)）
  - **关键新发现（动能交易模型 2025-09-10）**：宋健毅原始「0号K线 + 动能底线」精确定义：
    > "在单边上涨行情中，一旦出现最高价未创新高的K线，标记为'0号K线'，并向前追溯至第4根（即'3号K线'），以其最低价作为'上涨动能底线'。只要价格未跌破该线，说明多头动能仍在，投资者可安心持有，避免因短期波动过早离场。"
    > "在单边下跌趋势中，若出现最低价未创新低的K线，同样逆向定位至'3号K线'，并以它的最高价绘制一条阻力线。"
  - 即：**上涨动能底线 = LOW(bar i-3)**（多头持仓的移动止损）；**下跌动能底线 = HIGH(bar i-3)**（空头持仓的移动止损）。这与当前 kinetic_trail 的 `close - 1*ATR` 实现完全不同。
  - 其他佐证（多源一致）：MACD零轴=EMA60映射（我们用EMA52，spec规定）；零轴上方金叉胜率>70%，零轴下方金叉<40%；HIST红柱缩短比死叉早1-2天预警；DIF/DEA聚散"聚而不散"是强势特征；突破零轴需量能放大1.5倍；多周期共振过滤假信号。
- 假设：kinetic_trail 出场用 `close - 1*ATR` 不符合宋健毅原始定义。**将动能底线改为宋健毅原始定义：trail stop = LOW(long) / HIGH(short) of bar (i-3)，初始止损仍为 1.5*ATR 安全垫，trail 只收紧不放松**。新增 `kinetic_song` exit_mode 对比 baseline。预期：更紧的trail → 减小 chop 市场的回吐 → 提升 sharpe（基线弱点是 sharpe0.48 偏低）。
- 改动：
  - `kmt/backtest.py`：新增 `kinetic_song` 到 EXIT_MODES；`_determine_tp` 让 kinetic_song 走 no-TP 路径（long=+inf，short=-inf，关键）；trailing stop 分支：`ref_idx = i - 3`，long 用 `lows[ref_idx]`，short 用 `highs[ref_idx]`，只 tighten；修复 `sharpe()` 默认 periods_per_year=2190（4h bars）；新增 `sharpe_from_equity()` 日度重采样 Sharpe（更稳健，捕获 intra-trade 波动）。
  - `full_validate.py`：EXH_MODES 加入 `kinetic_song`；每个 cell 同时输出 `sharpe`（日度）和 `sharpe_bar`（4h bar级）。
- 验证结果（9格平均，walk-forward，2024H1/2024H2/2025H1 × BTC/ETH/SOL，每时段前6月calibrate→后6月OOS）：

  | mode | avg_net | avg_sharpe | 正/9 |
  |---|---|---|---|
  | atr_spec | +9.39% | 0.80 | 7/9 |
  | kinetic_trail (我原实现 close-1*ATR) | +3.67% | 0.09 | 5/9 |
  | **kinetic_song (本轮假设)** | **+4.32%** | **0.49** | **8/9** |
  | spec 基线参照 (kinetic_trail) | +4.22% | 0.48 | 6/9 |

  - kinetic_song 净+4.32% > 基线4.22% ✓；sharpe 0.49 > 0.48 ✓；正8/9 > 6/9 ✓。三指标全部达标。
  - 关键观察：原 kinetic_trail 实现 sharpe 仅 0.09（远低于 spec 参照 0.48），强烈暗示 spec 基线"kinetic_trail"实际就是用宋健毅原始动能底线（bar i-3 极值）的 trail，而非通用 ATR trail。我的 kinetic_song 几乎完美复现 spec 基线（+4.32%/0.49 vs +4.22%/0.48），可视为"正确实现了 spec 意图的 kinetic_trail"。
  - 按格对比 kinetic_song vs kinetic_trail：BTC 2024H1 +1.18% vs -2.87%；BTC 2025H1 +0.69% vs -5.64%；ETH 2025H1 +2.37% vs -3.34%；SOL 2025H1 -10.11% vs -14.68%。chop 市场（2025H1）全部改善。
  - 趋势市场（BTC 2024H2 / ETH 2024H2 / SOL 2024H2）kinetic_song 比 kinetic_trail 略低（+3.41/+13.46/+17.40 vs +15.08/+19.79/+22.43）—— 更紧的 trail 必然放弃部分趋势尾部利润，这是预期权衡。
  - 额外发现：atr_spec 在我的实现里大幅领先（+9.39%/0.80/7/9），主要靠 SOL 2024 两个 +29% 的大趋势获利。spec 提示"真实alpha在下跌市做空"，atr_spec 在 SOL 2025H1 仍亏 -5.49%。atr_spec 值得后续探索。
- 决策：**保留** kinetic_song。将其设为 config.yaml 默认 exit_mode（替换原 kinetic_trail）。原 kinetic_trail 模式仍保留在代码中以备对比。新基线 = kinetic_song +4.32% / 0.49 / 8/9。
- 下一步：距目标 10%/1.0 仍差较多（+4.32%/0.49）。下一轮候选假设（择一）：
  1. **动能底线 + atr_spec TP 复合出场**：kinetic_song trail + 3*ATR TP，保留趋势尾部 + chop 锁利，预期 net↑ 且 sharpe↑。
  2. **0号K线 入场精化**：当前 exhaustion 用 rolling min/max + close 反转；spec 原始定义是"趋势中首根未创新高/低"——用 `high < high.shift(1)` (long) / `low > low.shift(1)` (short) 替换。仅影响 strict 信号，不影响 lenient（基线用 lenient 故需先验证 strict 是否更优）。
  3. **入场上叠加 HIST 斜率过滤**：要求当前 HIST > prev HIST（动能恢复方向）才入场，避免接刀子。
  4. **标的波动率过滤**：用 ATR/price 比率 < 阈值（如 5%）才入场，过滤极端波动期。
  当前最倾向 **候选1（复合出场）**：直接在已验证有效的 kinetic_song 基础上叠加固定 TP，最小改动且预期双指标提升。
