# 宋健毅K线动能理论自动量化交易系统 — 迭代研发日志

## 项目目标
- 主周期 4h / lenient 信号 / 3标的(BTC/ETH/SOL) / 1.5年walk-forward
- 当前目标: 净 ≥ 10% 且 sharpe ≥ 1.0 → 达标转监控
- 历史基线 (R0): kinetic_trail 9格平均净 4.22% sharpe 0.48 6/9 正 (原代码已回滚)

## 已验证无效方向 (勿重复)
- kinetic_atr: ATR兜底破坏动能底线惰性
- quality_sizing: lenient质量无区分度
- asymmetry / adaptive: 不如纯kinetic_trail

---

### 2026-07-19 第1轮 (自举重建 + 结构性动能底线)

**搜索发现:**
- WebSearch "宋健毅 K线动能理论 归零轴 动能底线 0号K线" 找到多篇2025年文章
- 真正定义澄清 (与之前实现不同):
  - **0号K线 (uptrend)** = 单边上涨中第一根 high 未创新高的K线 (high[i] < high[i-1])
  - **0号K线 (downtrend)** = 单边下跌中第一根 low 未创新低的K线 (low[i] > low[i-1])
  - **3号K线** = 从0号K线往回数第3根
  - **上涨动能底线** = 3号K线的最低价 (sticky 支撑线)
  - **下跌动能底线** = 3号K线的最高价 (sticky 阻力线)
  - 出场: **收盘价**有效跌破/突破动能底线 (避免盘中假突破)
  - 更新: 出现新0号K线则底线刷新; 多头只上移/空头只下移 (ratchet-only)
- MACD零轴文章佐证: DIF穿零轴+HIST背离比金叉死叉更可靠; 红绿柱缩短先于死叉1-2天

**假设 H1:**
用结构性动能底线 (0号K线 + 前第3根K线的low/high, ratchet-only) 替代当前 ATR-buffered 5bar rolling min trailing stop。
理由: 当前 kinetic_trail 用 `recent_5bar_low - 0.5*ATR`, 底线随波动率漂移过快, 回调即扫损。
真正的动能底线是结构性 sticky — 只在0号K线出现时更新, 期间不动, 给趋势呼吸空间。
预期: 减少whipsaw → 提升win rate和sharpe。

**改动:**
- `kmt/indicators.py`: KineticConfig 加 `zero_k_lookback=3`, `zero_k_confirm_bars=3`; 新增 `_compute_zero_kinetic_baselines()` 产出 `zero_k_long/zero_k_short/kinetic_baseline_long/kinetic_baseline_short` 列; `compute_all` 调用之
- `kmt/backtest.py`: EXIT_MODES 加 `"kinetic_zero"`; 新增 `_kinetic_zero_trail()` — long 用 `bl_long[i-1]` ratchet up, short 用 `bl_short[i-1]` ratchet down, 初始stop=1.5ATR兜底, intraday low/high触发
- `full_validate.py`: 3标的×3时段(2024H1/2024H2/2025H1)×{atr_spec, kinetic_trail, kinetic_zero} = 27格; walk-forward每段train=前6月calibrate_thresholds→test=后6月OOS; 60天buffer做指标warmup

**验证结果 (9格/模式):**
| 模式 | avg_net | avg_sharpe | 正格 | avg_trades | avg_win |
|---|---|---|---|---|---|
| atr_spec | -0.55% | 0.07 | 5/9 | 9.9 | 0.39 |
| kinetic_trail (基线) | 5.73% | -0.77 | 5/9 | 10.9 | 0.26 |
| **kinetic_zero (新)** | **6.83%** | **0.70** | **6/9** | 11.3 | **0.46** |

vs 历史基线 4.22%/0.48: net PASS (6.83>4.22), sharpe PASS (0.70>0.48)
vs 当前kinetic_trail: net +1.10pp, sharpe +1.47, win +20pp, 正格 +1
最强改善: BTC 2024H1 (-1.86%→+10.76%), ETH 2024H1 (-4.37%→+10.41%), SOL 2024H2 (-7.76%→+0.60%)
唯一明显退步: BTC 2024H2 (33.04%→8.46%) — 强趋势中kinetic_trail锁利更快, kinetic_zero给太多空间

**防前视审计:**
- 0号K线检测只用 highs[i-1], highs[i-2] 等过去数据
- trailing 用 `bl_long[i-1]` (前一根已收盘的baseline, 不用当前根)
- entry pending_signal机制不变 (bar i close → bar i+1 open)
- concordance close_time np.searchsorted对齐不变
- apply_cost round-trip 0.31% 不变 (烟雾测试验证)

**决策: 保留 kinetic_zero**
- 净 6.83% > 4.22% ✓
- sharpe 0.70 > 0.48 ✓
- kinetic_zero 成为新的有效基线 (config.yaml保留kinetic_trail做spec-compliant默认, full_validate.py同时跑3模式)

**下一步:**
- 第2轮基线: kinetic_zero 6.83%/0.70/6正
- 距目标 10%/1.0 还差: net +3.17pp, sharpe +0.30
- 弱点分析: BTC 2024H2 强趋势中kinetic_zero给太多空间; SOL整体偏弱 (3段有2段接近0或负)
- 候选方向 (择一):
  1. 入场时机细化: 用HIST柱体斜率/MACD柱缩短时机精化零轴turn检测 (理论文: 红柱缩短先于死叉1-2天)
  2. 趋势强度分流: ADX>25强趋势用kinetic_trail快速锁利, ADX<=25用kinetic_zero给空间 (mode switching)
  3. 标的波动率过滤: SOL波动率过高/信号噪音大, 加ATR/price比率过滤
  4. 动能背离强化: 加price新低+HIST谷值抬高的底背离检测 (Song理论: "底背离买")
