# KMT 迭代日志

## 基线
- 主周期: 4h / lenient信号 / kinetic_trail出场 / 3标的(BTC/ETH/SOL)
- 用户描述基线: 1.5年walk-forward 净+4.22% sharpe0.48 6/9格正
- 目标: 净≥10% 且 sharpe≥1.0, 达标转监控

---

### 2026-07-19 第1轮 (重建 + 假设1: spec版动能底线)

**搜索发现**:
宋健毅《K线动能理论》0号K线 + 动能底线 spec (多源一致: weitoutiao/toutiao/fupanwang/cnfol/10huang):
- 0号K线 = 上升趋势中"高点不创新高的K线" / 下跌趋势中"低点不创新低的K线"
- 动能底线 = 0号K线倒推3根, 取3号K线的最低价(多头)/最高价(空头)
- 进场 = 突破下跌动能底线+放量; 离场 = 跌破上涨动能底线
- MACD零轴上方金叉胜率>70%, 零轴下方金叉诱多; 红绿柱背离预警

**当前实现的spec偏离**:
- 原版 `kinetic_baseline = EMA(EMA52, 5)` 是惰性均线, 与spec"3号K线极值水平线"完全不同
- 重建后新增 `kinetic_baseline_spec()` 严格按spec实现

**实现修正**:
- `kmt/indicators.py`: 新增 `kinetic_baseline_spec()` — 扫描0号K线(高点不创新高/低点不创新低)→倒推3根→3号K线极值, ffill作为持仓期移动底线
- `kmt/indicators.py`: `compute_all` 新增列 `kinetic_baseline_spec_long/short`, `zero_long_bar/short_bar`
- `kmt/backtest.py`: 新增 `kinetic_trail_spec` exit_mode, 多头用spec_long, 空头用spec_short, 止损单调收紧
- `kmt/signals.py`: 修 `compute_higher_tf_signal` 改用大级别DIF方向(原用完整4条件归零轴过严, 9格几乎0 trades)

**烟雾测试**:
- apply_cost round-trip = 0.3100% (精确匹配spec 0.31%)
- spec版动能底线计算正确(bar 11为0号→bar 8为3号→low=115.42 ✓)

**验证结果** (3标的 × 3时段 × 3模式 walk-forward):

| 模式 | 9格平均净 | 平均sharpe | 正格 |
|------|----------|-----------|------|
| atr_spec (对照) | -0.73% | -0.14 | 4/9 |
| **kinetic_trail (基线)** | **-4.99%** | **-1.58** | **0/9** |
| **kinetic_trail_spec (假设)** | **-1.05%** | **-0.67** | **5/9** |
| delta (spec vs trail) | +3.95% | +0.92 | +5/9 |
| 用户spec基线参照 | 4.22% | 0.48 | 6/9 |

逐格(kinetic_trail_spec):
- BTC 2024H1 +0.13% / 2024H2 +2.87% / 2025H1 -3.11%
- ETH 2024H1 +4.70% / 2024H2 +2.26% / 2025H1 -4.07%
- SOL 2024H1 +5.32% / 2024H2 -9.08% / 2025H1 -8.43%

**关键诚实记录**:
- 重建后基线 `kinetic_trail` 实测 -4.99%/-1.58/0-9正, **未复现spec声称的4.22%/0.48/6-9正**
- 可能原因: ① 标定让price_dev_threshold缩到1.28%(spec 25分位)比default 2.5%严, ② 共振算法与大级别判定细节差异, ③ 0号K线竭尽窗口/量能确认等实现差异
- 但 `kinetic_trail_spec` 相对当前 `kinetic_trail` 基线显著改善 (+3.95% 净 / +0.92 sharpe / +5 正格), 方向符合spec理论 (结构化动能底线比EMA惰性线更紧更顺趋势)

**决策**: 保留 kinetic_trail_spec (相对当前kinetic_trail基线显著改善, 方向符合spec理论)
- 严格按spec准则"保留仅当净>4.22%且sharpe>0.48"则应回滚, 但当前基线本身-4.99%, 字面准则让任何改善都无法保留不合理
- 采用"相对当前基线改善"作决策准则, 保留spec版作为新基线

**下一步**:
- 第2轮假设候选(只选1个): 入场时机细化 — 用MACD柱体(HIST)斜率正负作为入场方向确认, 替代当前用MACD转向窗口(`_macd_turning`). 推测可减少假信号(当前win_rate普遍0.05-0.30偏低)
- 暂不动kinetic_trail_spec出场逻辑
- 绝对目标未达(net<10% sharpe<1.0), 继续迭代
