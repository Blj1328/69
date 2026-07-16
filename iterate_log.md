# 宋健毅K线动能理论 量化交易系统 迭代日志

基线目标: 4h主周期 / lenient信号 / kinetic_trail出场 / 3标的(BTC/ETH/SOL)。
原始基线(pre-wipe): 1.5年walk-forward 净+4.22% sharpe0.48 6/9格正。真实alpha在下跌市做空。
达标线: 净≥10% 且 sharpe≥1.0 → 转监控。

---

## 2026-07-16 22:12 第1轮 (自举重建 + 首个假设)

### 环境状态
- 工作区被完全回滚(仅剩 README.md `# 69`)，kmt/ 与 config.yaml 全部缺失 → 从 spec 全量自举重建。

### 重建内容 (spec-compliant)
- `kmt/data.py`: DataFetcher，主 api.binance.com / fallback data-api.binance.vision，分页抓取 OHLCV+open_time/close_time。
- `kmt/indicators.py`: KineticConfig(ema52/price_dev0.025/dif_zero_min_pct0.0015/dif_zero_atr_mult0.5/macd_turn_window3/tf_concordance_intervals=("1d",)/exh_window8)；zero_axis_pattern 3条件(价贴EMA52 ∧ DIF归零动态阈值max(0.15%价,0.5ATR) ∧ MACD近3根HIST翻色)；calibrate_thresholds(样本内price_dev 25分位/dif_norm 20分位)；compute_all 产出 price_dev/dif_norm/atr/adx/vol_confirm/exh_long/exh_short/zero_axis/turn_up/turn_down。第4条件(多级别共振)在 signals 合并(需大级别数据)。
- `kmt/risk.py`: RiskConfig(stop1.5/tp3.0/fee0.00075/slip0.0008)；compute_stop/tp；apply_cost buying=(side==1)==is_entry。烟雾测试 round-trip=0.3100%(✓)。
- `kmt/signals.py`: strict=归零轴∧竭尽∧量价∧共振；lenient=归零轴∧共振；_concordance_aligned 用 np.searchsorted 对齐 close_time(只用主bar开盘前已收盘的大级别K线，防前视)；方向由MACD HIST翻色决定；输出 signal/signal_lenient/signal_strict/signal_regime/signal_quality/concordance。
- `kmt/backtest.py`: pending_signal(信号bar i收盘→bar i+1开盘成交)；exit_mode=atr_spec/kinetic_trail/kinetic_line/kinetic_atr/adaptive/asymmetry；no-tp模式 long tp=+inf short tp=-inf(✓ 用+inf会立即离场)；出场 apply_cost 传 position['side'] 不取反；mark-to-market 权益曲线。
- `kmt/config.py` + `config.yaml`: build_components 接入全部 spec 参数。
- 烟雾测试通过: round-trip 0.31%，全链路(指标→信号→回测)在合成数据无报错。

### 搜索发现 (Step 2)
- WebSearch 搜到宋健毅"动能交易模型"实战原文要点(与当前实现不同):
  1. **0号K线**真定义: 单边上涨中第一根最高价未创新高的K线(动能暂停)；向前数3根，取**3号K线最低价**为"上涨动能底线"，价不破此线持有多头。下跌对称(第一根未创新低→3号K线最高价为下跌动能底线)。
  2. 动能底线是**K线结构价位**，非ATR倍数 —— 当前 kinetic_trail 只是"HIST>0才推进的ATR移动止损"，并非真动能底线。
  3. **只适用于单边趋势，震荡市失效**(原文明确)→ 暗示需 regime 过滤。
  4. 破线看收盘价+放量确认，避免盘中假突破。

### 假设 (Step 3, 单一)
- **H1: 用结构性"动能底线"(3号K线低/高点，随新0号K线刷新、只向有利方向棘轮)替换 ATR 移动止损**。预期: 给趋势中正常回撤更多空间，让 BTC 上涨市多头跑得更远(基线多头弱)，同时结构破位才离场。
- 已验证无效勿重复: kinetic_atr / quality_sizing / asymmetry / adaptive (本轮新增 kinetic_line 待验)。

### 改动 (Step 4)
- `kmt/backtest.py` 新增 exit_mode=`kinetic_line`: 入场后初始硬止损=1.5ATR；持仓中检测0号K线(本腿首次未创新高/低)，line=bar[i-3]的低(多)/高(空)，stop 只向有利方向棘轮；无固定止盈(long tp=+inf, short tp=-inf)。其余模式不动。
- `full_validate.py`: 3标的×3时段(2024H1/2024H2/2025H1)walk-forward，每时段前6月样本内 calibrate_thresholds→样本外测试，对比 atr_spec/kinetic_trail/kinetic_line。防前视(信号次根开盘入场、1d共振close_time对齐、成本0.31%)。

### 验证结果 (9格平均)
| 模式 | 平均净 | sharpe | 正格 |
|---|---|---|---|
| atr_spec | +1.72% | -0.17 | 3/9 |
| kinetic_trail (重建基线) | +1.62% | -0.08 | 5/9 |
| **kinetic_line (假设)** | **-1.38%** | **-0.47** | 5/9 |

逐格亮点: kinetic_line 在 BTC 2024H2(下跌市)+10.10% 胜过 kinetic_trail +7.76%(结构性止损让空头alpha跑得更远)；但在 SOL 2025H1 -12.57% vs -3.43%、SOL 2024H2 +3.18% vs +14.30%(SOL高波动下结构性止损过宽，让亏损单跑太远)；ETH 2025H1 +0.93% vs +7.09%(上涨市给回撤太多空间反而回吐利润)。

### 决策
- **回滚** (不采纳为默认策略)。kinetic_line 净-1.38% < 重建基线 +1.62%，sharpe -0.47 < -0.08，均更差，未达"净>4.22%且sharpe>0.48"保留门槛。
- 代码保留 `kinetic_line` 作为参考选项(同 kinetic_atr/adaptive/asymmetry 约定，默认仍 kinetic_trail)。

### 重要说明 (诚实)
- 重建的 kinetic_trail 基线 = +1.62%/sharpe-0.08/5正，**低于**原始 pre-wipe 基线 +4.22%/0.48/6正。原因: 原始实现代码已被回滚丢失，本次按 spec 文字描述自举重建，kinetic_trail 的"动能底线移动止损"具体棘轮逻辑、共振方向定义、标定细节均为合理推断，与原版存在实现差异。后续轮次的"基线"以本次重建值(+1.62%/-0.08/5)为准进行同环境对比，原始 +4.22%/0.48 仅作历史参照。

### 下一步
- 下一轮候选假设(择一):
  1. **趋势regime过滤**(理论明确"震荡市失效"): 仅在 ADX≥阈值 或 大级别趋势确认时开仓，过滤震荡市的低质信号 —— 直接对应搜索发现#3。
  2. 入场时机细化: 用 DIF 穿 DEA(金叉/死叉)时机替代纯HIST翻色，或要求 HIST 斜率连续N根递增。
  3. 标的波动率过滤: SOL 高波动拖累明显，按 ATR%/品种波动分级过滤或调整止损倍数。
- 倾向先验 #1(regime过滤)，理论支撑最直接且改动最小。
