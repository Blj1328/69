# 宋健毅K线动能理论自动量化交易系统 - 迭代研发日志

基线: 4h主周期 / lenient信号 / kinetic_trail出场 / 3标的(BTC/ETH/SOL)
目标: 净≥10% 且 sharpe≥1.0, 达标转监控

---

### 2026-07-19 第1轮

- **搜索发现**: WebSearch找到宋健毅K线动能理论真实形态定义（2025年多个源):
  - **0号K线**: 上升趋势中"最高价未创新高"的K线（多头跑累喘气）; 下跌趋势中"最低价未创新低"的K线（空头砸不动）。基于**价格本身**, 不是MACD柱
  - **3号K线**: 从0号K线往前数第3根
  - **动能底线**: 多头=3号K线最低价 (主力成本, 跌破=多头衰竭离场); 空头=3号K线最高价 (套牢盘压力, 突破=空头衰竭进场做多)
  - 关键细节: 用收盘价判断突破/跌破; 突破时放量更可靠; 只适合单边趋势; 跌破动能底线时若放量=恐慌出逃赶紧跑
  - MACD零轴补充: DIF上穿0轴+收阳+放量=趋势转强确认; 零轴上金叉胜率>70%零轴下<40%; 红绿柱缩短比金叉死叉早1-2天预警

- **假设**: 替换`kinetic_trail`(20根最低low的max trailing stop)为基于真实理论的`kinetic_0k`(0号K线往前第3根的low/high作为动能底线, trail只上移/下移)。预期: 止损更紧贴"主力成本", 更早识别动能衰竭, sharpe提升

- **改动**:
  - `kmt/indicators.py`: 加 `compute_kinetic_floor(df, zero_lookback=3)`, 识别0号K线(要求前一根是近3根新高/新低, 即趋势上下文), 计算3号K线价位作为动能底线, trail只上移/下移, 加sanity check(多头底线必须<当前close否则NaN)
  - `kmt/indicators.py`: `compute_all` 输出 `kinetic_floor_long/short` + `zero_kbar_long/short` 列
  - `kmt/backtest.py`: 加 `exit_mode='kinetic_0k'`, 入场时stop取kf_long_arr/kf_short_arr, 每bar用预计算序列更新stop
  - 防前视: 0号K线只用当前及历史bar的high/low, 无未来信息; sanity check防stale底线

- **验证结果** (3标的×3时段walk-forward, 样本内6月calibrate→样本外6月测试):
  - kinetic_trail 基线: 9格平均净+18.18% sharpe+0.43 正5/9 (本次重建环境基线, 高于原基线4.22%/0.48/6正, 可能因calibrate/concordance实现细节差异)
  - kinetic_0k 新假设: 9格平均净+1.27% sharpe+0.24 正4/9
  - 差异: 净-16.90pp sharpe-0.18
  - 典型对比: ETH 2024H1 (大上涨行情) kinetic_trail +101%/2.18 vs kinetic_0k +17%/1.64 (错过大行情); SOL 2024H2 kinetic_trail +35%/1.16 vs kinetic_0k -12%/-0.50; BTC 2024H2 kinetic_trail +60%/1.76 vs kinetic_0k +30%/2.65 (收益低但sharpe高)
  - 模式观察: kinetic_0k的win_rate普遍更高(多数cell 40-80% vs 30-40%), 但平均收益更低 → "小赚大亏"模式: stop过紧过早止损, 错过大趋势行情

- **决策**: 回滚 (净1.27% < 4.22% 且 sharpe0.24 < 0.48, 且全面不如同环境基线kinetic_trail)
  - 代码保留 `exit_mode='kinetic_0k'` 作为可选对比, config.yaml继续用 `kinetic_trail`

- **下一步方向**:
  - kinetic_0k的"小赚大亏"提示: 纯宋健毅底线太紧, 需要"宽底线+趋势过滤"组合
  - 思路A: 入场时用kinetic_0k的3号K线价位作为**初始stop**, 但trail仍用kinetic_trail的20根trailing max → 取两者之长 (初始紧+trail宽)
  - 思路B: 给kinetic_0k加一个"趋势强度过滤"(ADX>20或EMA52斜率为正), 仅在强趋势中启用紧stop
  - 思路C: 探索搜索发现的另一关键理论"下跌趋势突破3号K线最高价=进场做多"(目前我们做空居多, 反向用抄底信号可能更适合上涨市)
  - 优先试思路A (复合止损: 初始kinetic_0k + trail kinetic_trail)

---
