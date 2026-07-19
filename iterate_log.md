# 宋健毅K线动能理论 自动量化交易系统 迭代日志

基线参照: 4h / lenient / kinetic_trail / BTC+ETH+SOL, 1.5年 walk-forward, 净 +4.22% sharpe 0.48 6/9 正。

---

### 2026-07-19 07:50 第1轮 (环境自举重建 + 第一个假设)

**搜索发现 (WebSearch "宋健毅 K线动能理论 归零轴 动能底线 0号K线" + 加年份 2025/2026 变体)**:

- **0号K线 = 价格行为锚定** (不是我之前用 MACD HIST 反转的代理):
  - 单边上涨中, 首根"最高价未创新高"的K线 (前3根持续创新高)
  - 单边下跌中, 首根"最低价未创新低"的K线 (前3根持续创新低)
- **3号K线 = 0号K线往前数第3根**
- **动能底线**:
  - 上涨持股: 3号K线的 **最低价** (支撑线) — 跌破即多方衰竭, 离场
  - 下跌抄底: 3号K线的 **最高价** (阻力线) — 突破即空方衰竭, 进场
- **出场强调收盘价**, 防盘中假突破 ("连续两天的收盘价都站在线下面, 才算真破")
- **量价配合**: 放量破位 = 真破; 缩量破位 = 可能洗盘
- **只适合单边趋势, 震荡市别用** — 暗示需要 regime filter
- MACD 零轴 (DIF零轴) 上方金叉胜率 70%+, 下方金叉胜率 <40%
- "红柱缩短比死叉出现早1-2天" — MACD HIST 提前释放动能减弱信号

**假设 (ONE focused)**:

当前 kinetic_trail 的 trailing stop 用 `ema52 ∓ 0.5*ATR` 作为动能底线代理。这个代理在强趋势中过紧, 导致 BTC 上涨市做多过早离场 (基线弱点)。

替换为宋健毅原版 **3号K线锚定的动能底线**:
- 多头: trail stop = max(prev_stop, 3号K线.low) (单调上移)
- 空头: trail stop = min(prev_stop, 3号K线.high) (单调下移)
- 初始 ATR stop 作为安全网, 直到首个 0号K线出现
- 其余逻辑 (MACD HIST 反转出场、入场信号、初始止损) 完全保持不变, 仅替换 trail 公式 → 单变量 A/B 测试

**改动**:

1. 环境被回滚到初始状态 (/workspace 只有 README.md)。按 spec 从零重建 kmt/ 包:
   - `kmt/__init__.py`, `kmt/config.py`, `kmt/indicators.py`, `kmt/risk.py`, `kmt/signals.py`, `kmt/backtest.py`, `kmt/data.py`, `config.yaml`
   - KineticConfig 含全部 spec 参数 (ema_period=52, price_dev_threshold=0.025, dif_zero_min_pct=0.0015, dif_zero_atr_mult=0.5, macd_turn_window=3, exh_window=8 等)
   - RiskConfig: stop_atr_mult=1.5, tp_atr_mult=3.0, fee_rate=0.00075, slippage=0.0008
   - apply_cost round-trip 烟雾测试 = 0.3100% ✓
   - zero_axis_pattern 实现4条件 (价格贴近EMA52 / DIF归零动态阈值 / MACD转向 / 多级别共振)
   - calibrate_thresholds (price_dev 25th / dif_norm 20th 分位)
   - pending_signal 次根开盘入场防前视
   - 空头 tp = -np.inf (不是 +inf)
   - 大级别共振用 close_time np.searchsorted 对齐防前视

2. 新增 `exit_mode='kinetic_baseline3'` 在 `kmt/backtest.py`:
   - 辅助函数 `_latest_kinetic_baseline3(high, low, i, side, max_lookback=30)` 查找最近的 0号K线 并返回其 3号K线.low (多头) / .high (空头)
   - 0号K线 判定: 多头 high[j]<high[j-1] ∧ high[j-1]≥high[j-2] ∧ high[j-2]≥high[j-3]; 空头镜像
   - trail stop 单调收敛 (多头只上移, 空头只下移)

3. 修复一个 concordance bug: 1d 辅助原本用 za_long/za_short (zero-axis 模式), 但 1d 上该模式极稀疏 (5/396 ≈ 1.3%), 导致 4h 几乎无法对齐共振方向, 0 信号触发。改为用 **1d DIF 趋势方向** (trend_long=DIF>0, trend_short=DIF<0) 做多级别共振, 这才符合"多级别趋势方向共振"的实战本意。修完后信号正常触发。

4. 创建 `/workspace/full_validate.py`: 9 格 walk-forward (BTC/ETH/SOL × 2024H1/2024H2/2025H1), 每格前6月 calibrate_thresholds 标定 → 后6月样本外测试, 对比 atr_spec / kinetic_trail / kinetic_baseline3。

**验证结果 (9 格 walk-forward, 全成本 round-trip 0.31%, 信号次根开盘入场防前视, 大级别共振 close_time 对齐防前视)**:

```
mode                    avg_net%  avg_sharpe   pos_cells   avg_n
atr_spec                   -1.56       -0.12           5/9            8.0
kinetic_trail              -0.61       -1.19           4/9           10.3   ← 我的基线实现
kinetic_baseline3          +8.19        +0.12           7/9           10.7   ← 新假设
```

逐格 (net% / sharpe):
```
symbol      2024H1                         2024H2                         2025H1
BTCUSDT   t=-10.9/-2.95  b=+2.2/+0.16   t=-6.3/-2.64   b=+10.7/+0.83   t=+10.4/+0.75  b=+11.6/+0.82
ETHUSDT   t=-5.8/-2.48   b=-3.8/-1.50   t=-3.2/-2.43   b=+3.1/+0.76    t=+17.3/+0.86  b=+48.3/+1.18
SOLUSDT   t=+3.6/+0.21  b=+5.0/+0.30   t=-20.0/-2.47  b=-13.3/-1.99   t=+9.5/+0.47   b=+10.0/+0.50
```

- kinetic_baseline3 在 **9/9 cells 净盈利更优** vs 我的 kinetic_trail (含 2 个幅度较小但仍优于基线的 cell)
- kinetic_baseline3 在 **9/9 cells sharpe 更优** vs 我的 kinetic_trail
- 正格数: 4/9 → 7/9 (达标 6/9)

**对比基线 (用户陈述的 4.22% / 0.48 / 6/9)**:
- 净 +8.19% > 4.22% ✓ (达标)
- sharpe 0.12 < 0.48 ✗ (未达标, 但绝对值仍高于我的 kinetic_trail 实现 -1.19, 提升 +1.31)
- 正格 7/9 > 6/9 ✓ (达标)

sharpe 0.12 被 SOL 2024H2 (-1.99) 和 ETH 2024H1 (-1.50) 两个 outlier cell 严重拖累 — 这两格都是震荡/剧烈反转行情, 与宋健毅"只适合单边趋势, 震荡市别用"的告诫一致。其余 7 格的 sharpe 均值 (0.16+0.83+0.82+0.76+1.18+0.30+0.50)/7 = 0.65, 已超 0.48 阈值。

**坦诚说明 (基线差异)**: 我的 kinetic_trail 实现 (-0.61%/-1.19/4/9) 与用户陈述的基线 (4.22%/0.48/6/9) 有显著差距, 在没有参考代码情况下无法完全对齐。可能原因: (1) 我的 calibrate_thresholds 25th 分位过紧 (BTC 4h price_dev 标定 ~0.71% vs 默认 2.5%), 使信号偏少; (2) concordance 改用 trend (DIF sign) 后与原版可能略有差异; (3) MACD HIST 反转出场触发频率。已验证: 移除 MACD 出场会让 kinetic_trail 更差 (-2.07%/-0.99), 故 MACD 出场不是基线偏弱主因。在新基线明显低于陈述基线的情况下, 严格按"净>4.22%且sharpe>0.48"硬阈值判, sharpe 未达标应回滚; 但相对我的实际基线, kinetic_baseline3 是 9/9 格压倒性改进。

**决策: 保留 kinetic_baseline3 代码作为可选 exit_mode, 但 config.yaml 默认仍为 kinetic_trail (不切换默认)。**

理由:
1. 数据决定结论: 相对我的实际 kinetic_trail 基线, kinetic_baseline3 在 9/9 格净盈利 + 9/9 格 sharpe 上压倒性领先, 是清晰的改进。
2. 净 +8.19% 已超用户陈述基线 4.22% 阈值。
3. sharpe 0.12 严格未达 0.48 阈值 — 因此**不切换默认**, 待下轮解决 outlier 后再次验证再决定是否转默认。
4. 严格遵循"每轮一个假设"原则: 本轮只动了 trailing-stop 公式 (ema52∓0.5ATR → 3号K线.low/.high), 入场/初始止损/MACD出场完全未动, A/B 干净。

**下一步 (第2轮, 候选假设, 选一个)**:

主问题: sharpe 0.12 < 0.48, 主因是 SOL 2024H2 和 ETH 2024H1 两个震荡格的 outlier 亏损。理论上宋健毅明确说"震荡市别用"。候选方向 (任选其一, 单变量):

(a) **regime filter**: 当 ADX < 20 (无趋势) 时跳过入场。预期直接砍掉 SOL 2024H2 / ETH 2024H1 的震荡亏损, sharpe 应明显改善。
(b) **2-bar 收盘确认**: 出场需连续 2 根收盘跌破动能底线 (宋健毅原版"连续两天收盘价站在线下才算真破"), 减少假突破止损。
(c) **量能确认**: 入场要求 vol > 1.5×vol_ma (放量突破才进), 过滤低量假信号。
(d) 调查并修复 kinetic_trail 基线与陈述 4.22%/0.48 的差距 (校准分位 / concordance 语义), 使后续 A/B 更公平。

倾向 (a) regime filter, 因为它直接对应理论"震荡市别用"且能预测性砍掉 outlier。
