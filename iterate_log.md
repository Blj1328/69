# 宋健毅K线动能理论 - 迭代研发日志

基线: 4h主周期 / lenient信号 / kinetic_trail出场 / 3标的(BTC/ETH/SOL)
参考基线(用户给定): 1.5年walk-forward 净+4.22% sharpe0.48 6/9格正
达标目标: 净≥10% 且 sharpe≥1.0 → 转监控

---

### 2026-07-19 第69轮 (环境自举重建 + kinetic_spec假设)

**搜索发现:**
- WebSearch找到宋健毅原始"0号K线"定义(多源佐证):
  - 单边上涨中, high未创新高的K线 = "0号K线"
  - 向前回溯3根, 标记1/2/3号
  - **3号K线的最低价 = 上涨动能底线** (静态保持至下个0号K线更新, 只向有利方向移动)
  - 空头镜像: 下跌中low未创新低 → 0号 → 3号的最高价 = 下跌动能底线
- 关键认知: 当前实现 `_kinetic_floor` 用的是 `(close-atr).rolling(5).min()` 的ATR-rolling方式,
  并非宋健毅原始定义. 这是一个值得验证的偏离点.
- 辅助发现: 多源提到"MACD柱状图缩短比死叉早1-2天"、"零轴上金叉胜率>70%"、
  "结构+动能+共振"三位一体 — 为后续轮次备选方向.

**假设(本轮聚焦ONE):**
当前 kinetic_trail 的"动能底线"实现错误(ATR-rolling), 改为宋健毅原始定义:
0号K线(uptrend中high未创新高, 且前3根high递增) → 向前回溯3根 → 取3号K线的low作多头底线;
空头镜像. 该底线静态保持至下个0号K线更新, 只允许向有利方向移动.
预期: 真正spec-compliant的动能底线惰性更强, winner能跑更久, 提升sharpe.

**改动:**
1. 自举重建spec-compliant包(kmt/indicators.py, risk.py, signals.py, backtest.py, config.py, data.py),
   config.yaml — 烟雾测试 apply_cost round-trip = 0.3100% ✓
2. backtest.py 新增 `_kinetic_floor_spec()` + `kinetic_spec` exit_mode
3. **额外修正(影响所有模式):** 出场检查加入 gap-down 处理 —
   当 stop 被 ratchet 到 bar 开盘之外时, 用 open 成交而非不可能触及的 stop 价
   (long: if opens[i] <= stop → exit at opens[i]; short 镜像).
   这是correctness fix, 让所有模式的出场更真实.
4. full_validate.py: 3标的 × 3时段(2024H1/H2/2025H1) walk-forward,
   每时段样本内前6月calibrate_thresholds → 样本外6月测试.

**验证结果(9格walk-forward):**

| mode | avg_net | avg_sharpe | pos/9 | avg_n |
|---|---|---|---|---|
| atr_spec | 2.76% | -1.35 | 4/9 | 7.3 |
| kinetic_trail (新基线, 含gap-down fix) | 0.84% | -1.11 | 5/9 | 8.6 |
| kinetic_spec (新假设) | 1.16% | -2.22 | 3/9 | 6.9 |

9格明细:
```
symbol     period         atr_spec  kinetic_trail   kinetic_spec
BTCUSDT    2024H1     3.59%/sh0.93  15.58%/sh1.50  14.21%/sh0.87
BTCUSDT    2024H2    -5.93%/sh-0.79  -8.36%/sh-1.14 -13.00%/sh-3.33
BTCUSDT    2025H1    14.58%/sh1.30  12.41%/sh1.01  22.69%/sh0.87
ETHUSDT    2024H1    -8.60%/sh-14.41  -7.85%/sh-9.20  -8.60%/sh-14.41
ETHUSDT    2024H2   -15.51%/sh-1.53   4.44%/sh0.29  -6.50%/sh-0.29
ETHUSDT    2025H1    32.30%/sh1.83 -13.40%/sh-2.66 -22.91%/sh-4.86
SOLUSDT    2024H1     6.35%/sh0.57  -3.93%/sh-0.57  -0.79%/sh-0.03
SOLUSDT    2024H2    -0.97%/sh-0.05   2.52%/sh0.26  25.78%/sh1.12
SOLUSDT    2025H1    -0.96%/sh-0.01   6.17%/sh0.52  -0.46%/sh0.03
```

调试轨迹(诚实记录):
- v1: kinetic_spec floor无约束 → 净18813% sharpe6.10 9/9正 (荒谬, 100%胜率)
  → 发现bug: floor可ratchet到bar开盘之上, 出场却用stop价(bar从未触及该价)
- v2: 加gap-down fix(open≤stop→exit at open) → 净1.16%但sharpe-2.22 3/9正 (全是-0.31%小亏)
  → 发现bug: spec floor常高于entry(zero_axis信号在 consolidation, floor来自prior uptrend高于现价),
    导致入场即被gap-down出场
- v3: 加约束"floor必须在当前价之下才使用" → 上表最终结果

**决策: 回滚 kinetic_spec 改动.**
- kinetic_spec 净1.16% 仅略高于kinetic_trail 0.84%, 但sharpe-2.22远差于-1.11, 正格3/9远差于5/9.
- 不满足"净>4.22%且sharpe>0.48"保留条件.
- 已删除 _kinetic_floor_spec() 和 kinetic_spec exit_mode 分支, full_validate.py 的 EXIT_MODES 也移除.

**保留改动(非假设部分, 是correctness fix):**
- gap-down 出场修正(所有模式受益): 当 stop 被ratchet到bar开盘之外时用open成交.
- 这导致新基线 kinetic_trail = 0.84%/-1.11/5/9, 低于参考基线 4.22%/0.48/6/9.
  原因: 参考基线未处理gap-down, 出场价偏乐观. 新基线更诚实.
- 后续轮次对比时, 应使用新基线 0.84%/-1.11/5/9 作为参照.

**下一步:**
基线已下移到 0.84%/-1.11, 改进空间更大. 候选方向(下轮选ONE):
1. 入场时机细化: zero_axis信号 + MACD柱体斜率(柱体由缩转伸的首根, 比纯归零轴更早) —
   搜索发现的"红柱缩短比死叉早1-2天"启发.
2. 周期组合: 1h+4h共振(当前4h+1d, 1h入场更精细).
3. 标的过滤: 加波动率过滤(ADX>20或ATR/price>阈值才交易, 避免低动能市).
4. 止损结构: 分批止损(底仓+追踪仓, 底仓固定1.5ATR, 追踪仓用kinetic底线).
