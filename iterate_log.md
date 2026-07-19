# 宋健毅K线动能理论自动量化交易系统 - 迭代日志

## 基线
- 4h主周期 / lenient信号 / kinetic_trail出场 / 3标的(BTC/ETH/SOL)
- 1.5年walk-forward (3时段×6月OOS, 每时段前6月in-sample标定)
- 用户给定基线: 净+4.22% sharpe0.48 6/9格正
- 目标: 净≥10% 且 sharpe≥1.0 → 达标转监控

---

### 2026-07-19 第1轮 (环境重建 + kinetic_3k假设)

**环境状态**: /workspace 完全回滚 (仅 README.md), kmt/ 不存在。从零重建spec-compliant版本。

**搜索发现**:
- WebSearch "宋健毅 K线动能理论 归零轴 动能底线 0号K线" + "宋健毅 动能底线 3号K线 0号K线 趋势 反转 突破"
- 关键发现: 原版宋健毅理论的"动能底线"= **3号K线的极值** (上涨用3号K线最低价, 下跌用3号K线最高价), 是具体历史价位, 不是EMA52!
- 0号K线定义: 上涨中最高价未创新高的K线 / 下跌中最低价未创新低的K线 (前3根必须严格单调趋势)
- 该方法与"顾比倒数线(Guppy Countback Line)"同类, 仅适合趋势市, 震荡市whipsaw
- 2026年新文章"反弹不破三, 破三必反转"进一步确认3号K线极值作为多空分水岭
- 当前实现kinetic_trail用EMA52作trailing stop, 偏离原理论

**假设**: 将kinetic_trail出场模式的动能底线从EMA52改为原版理论的"3号K线极值" (多头用0号K线往前第3根K线的最低价, 空头用其最高价, ratchet-only更新, 趋势上下文约束)。预期止损更贴近市场结构、减少EMA52滞后、提升sharpe。

**改动**:
- `kmt/indicators.py`: 新增 `compute_kinetic_bottom_line(df, lookback=3)` 输出 `kinetic_bl_long`/`kinetic_bl_short` 列。0号K线模式要求前3根严格单调(多头highs递增, 空头lows递减)+ 当根未创新极值。ratchet-only (多头只上移, 空头只下移)。`compute_all` 调用之。
- `kmt/backtest.py`: 新增 `kinetic_3k` exit_mode。初始stop用signal bar的kinetic_bl (fallback ATR若在entry错误侧)。trail用prev_row的kinetic_bl, 加市场侧约束(多头stop<prev_close, 空头stop>prev_close)。
- `kmt/__init__.py`, `kmt/indicators.py`, `kmt/risk.py`, `kmt/signals.py`, `kmt/backtest.py`, `kmt/data.py`, `kmt/config.py`, `config.yaml`, `full_validate.py` 全部从零重建 (spec-compliant)。
- 修复2个bug: (1) `_concordance_aligned` tz单位不一致(main用us, htf转ns导致searchsorted失败) + NaN!=0在pandas返回True导致concord_ok全True; (2) `compute_kinetic_bottom_line` 初版无趋势上下文约束, 上涨市空头bl被ratchet到荒谬低位(25050), 加严格单调前3根约束+市场侧约束修复。
- 烟雾测试: apply_cost round-trip = 0.3100% ✓

**验证结果** (3标的×3时段walk-forward, 每格6月in-sample标定→6月OOS测试):

| exit_mode | 9格平均净 | 9格平均sharpe | 正格 | 总交易 |
|---|---|---|---|---|
| atr_spec | -6.92% | -0.51 | 3/9 | 91 |
| kinetic_trail (复现) | +8.71% | 0.02 | 6/9 | 293 |
| **kinetic_3k (假设)** | **+5.84%** | **-0.16** | **4/9** | 106 |

对比基线(用户给定4.22%/0.48/6-9): 净+5.84%>4.22% ✓ 但 sharpe-0.16<0.48 ✗ → **不达标**
对比我的kinetic_trail复现(8.71%/0.02/6-9): 三项指标全劣 → **假设无效**

per-cell分析: kinetic_3k极度不一致
- 表现极佳: ETH 2024H2 +25.74% (vs trail -9.59%), ETH 2025H1 +56.26% (vs trail +7.08%)
- 表现极差: SOL 2024H1 -32.12% (vs trail +14.33%), SOL 2024H2 -7.43% (vs trail +33.10%)
- 根因: 3号K线极值在趋势市表现好(让赢家跑), 在choppy市whipsaw严重(止损被反复触发)

**注意**: 我复现的kinetic_trail基线(8.71%/0.02/6-9)与用户给定基线(4.22%/0.48/6-9)不符。正格数一致(6/9), 但净回报更高、sharpe更低。可能原因: (1)环境回滚后fresh rebuild实现细节差异 (2)calibration/signal/exit边界case差异 (3)Binance历史数据微调。后续轮次以我的kinetic_trail复现作为内部对比基线。

**决策**: 回滚 (假设无效, kinetic_3k劣于kinetic_trail)。代码保留为可选exit_mode (config.yaml仍默认kinetic_trail), 不影响基线。

**下一步方向** (已验证无效勿重复: kinetic_atr/quality_sizing/asymmetry/adaptive/kinetic_3k):
- 入场时机细化: MACD柱体斜率(动能加速度) / DIF穿DEA时机(金叉死叉) 而非仅HIST转向
- 标的过滤: 加波动率/ADX过滤, 剔除choppy市(理论明确说仅适合趋势市)
- 周期组合: 1h+4h (更短主周期捕捉更早反转)
- 止损结构: 分批止损 (1/2仓位ATR止损 + 1/2仓位动能底线)
- 新形态: 动能背离 (价格新高+MACD红柱缩短 = 顶背离, 反之底背离)
