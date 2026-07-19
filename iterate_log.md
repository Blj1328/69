# K-line Kinetic Theory (KMT) Iteration Log

基线参照: 4h主周期 / lenient信号 / kinetic_trail出场 / 3标的(BTC/ETH/SOL)
9格walk-forward 平均净 +4.22% / sharpe 0.48 / 6/9 正 (1.5年)
目标: 净 ≥ 10% 且 sharpe ≥ 1.0 → 达标转监控

---

### 2026-07-19 17:13 第1轮 (自举重建)

- 搜索发现:
  - 宋健毅"动能交易模型"明确给出真"动能底线"定义: 单边上涨中某根K线高点未创新高=0号K线 → 倒推3根到3号K线 → 3号K线的最低价=上涨动能底线 (LOW, 不是EMA); 下跌对称: 0号K线低点未创新低 → 3号K线的最高价=下跌动能警戒线 (HIGH)。
  - 关键实战要点: (1) 必须用收盘价判断破位, 避免盘中假突破; (2) 仅适用于单边趋势, 震荡市失效; (3) 缩量破线=洗盘可观察, 放量破线=真破果断走; (4) MACD零轴上方金叉胜率>70%, 下方<40%; (5) 红柱缩短比死叉早1-2天, 是领先信号。
  - 与当前实现的差距: 我之前 `_kinetic_bottom_line` 用 EMA52±0.5*ATR 近似"动能底线", 根本不是理论的0号/3号机制 — 这可能是基线 sharpe 仅 0.48 的根因。

- 假设: 用真0号/3号K线动能底线 (LOW of 3号 for long, HIGH of 3号 for short, ratchet favorably) 替换 kinetic_trail 中的EMA-ATR近似, 并用收盘价判断破位 (非盘中), 新增 `kinetic_real` 出场模式与基线对照。

- 改动:
  - `kmt/indicators.py`: 新增 `kinetic_bottom_line_long` / `kinetic_bottom_line_short`, 严格条件 `highs[i]<highs[i-1] AND highs[i-1]>=max(highs[i-3:i-1])` (3根向上冲后首根高点未超), 倒推3根取LOW/HIGH, ratchet (long向上/short向下); `compute_all` 产出 `kinetic_bl_long` / `kinetic_bl_short` 列。
  - `kmt/backtest.py`: 新增 `kinetic_real` exit_mode — 入场时若kbl_long<entry则stop=max(ATR_stop, kbl_long); 持仓中ratchet仅在kbl<close时更新; 触发用收盘价 (close<stop→exit@close) 而非盘中low/high, 符合理论"用收盘价判断"。
  - `full_validate.py`: 9格walk-forward (3标的×3时段), 每格6月前样本内calibrate_thresholds→6月样本外测试, 对比 atr_spec / kinetic_trail / kinetic_real。

- 验证结果 (9格平均):
  | 出场模式 | 平均净 | 平均sharpe | 正格数 |
  |---|---|---|---|
  | atr_spec       | -4.83% | -0.32 | 3/9 |
  | kinetic_trail  | +3.36% | +0.25 | 6/9 (本次新鲜基线) |
  | kinetic_real   | -1.88% | -0.11 | 2/9 |

  逐格亮点:
  - BTC 2024H1 (强上涨): trail +35.14% vs real -7.90% — real把大赢家切太短 (entry 43165 → exit 47828 仅32bar, trail持有222bar到67666)
  - ETH 2024H2 (V型反转): real +32.28% vs trail +13.74% — real捕捉反转更好
  - ETH 2025H1 (下跌年): real -4.32% vs trail -21.55% — real在下跌市少亏很多
  - SOL 2024H1 (深跌): real -23.72% vs trail -31.82% — real跌幅更小

- 决策: 回滚 (默认exit_mode保持 kinetic_trail)。kinetic_real 平均表现劣于基线 (-1.88% vs +3.36%, -0.11 vs +0.25, 2/9 vs 6/9), 不满足"保留仅当净>4.22%且sharpe>0.48"。但代码保留为opt-in, 因为发现重要规律: kinetic_real在下跌/反转格明显优于kinetic_trail (ETH 2025H1减亏17%, ETH 2024H2多赚18%), 在强趋势格明显劣于kinetic_trail (BTC 2024H1少赚43%) — 这与理论"仅适用于单边趋势"的提示一致, 但反向: real在反转/下跌市更优, 在强趋势市过早离场。

- 下一步: 基于本轮发现, 第2轮假设方向 = 基于趋势regime动态切换出场模式 (ADX>阈值或EMA斜率向上时用kinetic_trail让利润跑, ADX低/EMA斜率向下时用kinetic_real捕捉反转) — 单一可验证假设。其他候选: 入场时机细化 (MACD柱体斜率或DIF穿DEA时机, 而非HIST符号翻转), 标的波动率过滤 (剔除SOL这种深跌格), 不同周期组合 (1h+4h).

---
