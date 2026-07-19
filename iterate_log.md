# 宋健毅K线动能理论 自动量化交易系统 迭代日志

基线参照: 4h主周期 / lenient信号 / kinetic_trail出场 / 3标的(BTC/ETH/SOL)。1.5年walk-forward 平均净4.22% sharpe0.48 6/9正。
目标: 9格平均净≥10% 且 sharpe≥1.0，达标转监控。
真实alpha在下跌市做空。

---

### 2026-07-19 第1轮 (自举重建 + true_kinetic_floor 假设)

**搜索发现**:
- 工作目录被完全回滚(/workspace 仅剩 README.md)，从零重建 spec-compliant 代码
- WebSearch 找到真宋健毅"0号K线/3号K线动能底线"模型精确定义:
  - 0号K线: 上涨中最高价未创新高的K线(high[i] < max(high[i-1..i-3])); 下跌中最低价未创新低
  - 3号K线: 从0号K线倒推第3根, 取其最低价=上涨动能底线(空头取最高价=下跌动能顶线)
  - 持有: 收盘价未跌破底线; 出场: 连续2根收盘价在线下=真破(或放量跌破)
  - 进场: 下跌趋势收盘价突破3号K线最高价=进场信号(放量更可靠)
  - 适用: 只适合单边趋势, 震荡市失效; MACD零轴上方金叉胜率>70%
- 关键: 真模型是**结构性价格底线**, 不是我之前 kinetic_trail 用的 DIF 反转

**假设**: 当前 kinetic_trail 用 DIF 反转作动能底线(失真且过激进)。用真·0号/3号K线结构性动能底线替换 DIF 反转出场, 能让赢单跑得更久、sharpe 提升。聚焦出场机制(单一变量)。

**改动**:
- 重建 kmt/{config,indicators,risk,signals,backtest,data}.py 全套 spec-compliant 代码
  - KineticConfig: ema_period=52, price_dev_threshold=0.025, dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5, macd_turn_window=3, tf_concordance_intervals=("1d",), exh_window=8
  - zero_axis_pattern 4条件: 价格贴近EMA52(偏差<2.5%) ∧ DIF归零动态阈值max(0.15%×价,0.5×ATR) ∧ MACD转向(最近3根HIST由负转正/由正转负) ∧ 多级别共振
  - _concordance_aligned: 用 close_time 的 np.searchsorted 对齐防前视(只用主bar收盘前已收盘的大级别K线)
  - apply_cost: buying=(side==1)==is_entry, round-trip≈0.31% (烟雾测试通过: 0.3100%)
  - pending_signal: 信号bar i收盘挂单→bar i+1开盘成交(防前视)
  - 空头无止盈 tp=-np.inf (避免 open<=inf 永真导致入场即离场)
- 新增 exit_mode="true_kinetic_floor": 0号K线检测(high[i]<max(high[i-1..i-3]))→floor=low[i-3], 只向有利方向移动; 出场=收盘跌破floor; 保留ATR硬性兜底
- 修复 sharpe 计算: 从 trade-level pnl 年化(产生-45~-71荒谬值)改为 bar-level mark-to-market 权益年化(4h, 2190 bar/年)
- 创建 full_validate.py: 3标的×3时段(2024H1/2024H2/2025H1) walk-forward, 每时段样本内前6月calibrate→样本外测试, 对比 atr_spec/kinetic_trail/true_kinetic_floor

**验证结果** (9格平均, sharpe已修复):
| 出场模式 | 平均净% | 平均sharpe | 正/9 | 平均交易数 |
|---|---|---|---|---|
| atr_spec | -1.16 | -0.13 | 4/9 | 10.3 |
| kinetic_trail (我重建基线) | 0.73 | -0.26 | 3/9 | 12.0 |
| true_kinetic_floor (新假设) | -0.40 | -0.31 | 4/9 | 13.1 |

对比 spec 基线 4.22%/0.48/6/9。

true_kinetic_floor 逐格净收益 vs kinetic_trail (5胜4负):
- 胜: BTC 2024H1(+5.47), ETH 2024H1(+1.04), ETH 2024H2(+4.75), SOL 2024H2(+7.47), SOL 2025H1(+2.46)
- 负: BTC 2024H2(-11.58), BTC 2025H1(-11.89), ETH 2025H1(-1.18), SOL 2024H1(-6.78)
- 模式: 下跌/震荡市更好(符合理论, SOL 2024H2大跌时少亏7.47%), BTC大涨市过早出场(让出大段利润)

**决策**: 回滚。true_kinetic_floor 平均净-0.40% < 重建基线0.73% 且远低于spec基线4.22%; sharpe也略差。config.yaml 默认保持 kinetic_trail, true_kinetic_floor 代码保留为可选非默认。

**重要meta发现**: 我重建的 kinetic_trail 基线(0.73%/-0.26/3/9)远低于spec基线(4.22%/0.48/6/9), 说明重建存在缺陷:
1. BTC 2024H1 kinetic_trail 净-14.80% (spec基线该格应正) — DIF反转出场可能在震荡市频繁假信号
2. ETH/SOL 2024H2(下跌市) kinetic_trail 仍亏 — 与"真实alpha在下跌市做空"矛盾, 说明空头逻辑或出场有问题
3. 仅 BTC 2024H2/2025H1 大涨市 kinetic_trail 赚大钱(23.93%/20.64%)拉高均值

**下一步**: 第2轮聚焦修复重建基线本身(非新假设)。最可能方向: DIF反转出场太激进(单根DIF<0即出场), 应改为"动能底线持续N根"或"DIF跌破DEA且持续"。先诊断 kinetic_trail 在下跌市为何不赚(检查空头交易pnl分布), 再提单一聚焦修复。
