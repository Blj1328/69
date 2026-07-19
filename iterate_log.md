# 宋健毅K线动能理论自动量化交易系统 - 迭代研发日志

基线参照: 4h主周期/lenient信号/kinetic_trail出场/3标的(BTC/ETH/SOL)。1.5年walk-forward净+4.22% sharpe0.48 6/9格正。
目标: 净≥10%且sharpe≥1.0，达标转监控。
保留准则: 净>4.22% AND sharpe>0.48；否则回滚改动。

---

### 2026-07-19 第1轮

**搜索发现**:
WebSearch "宋健毅 K线动能理论 归零轴 动能底线 0号K线" 确认核心概念:
- 0号K线: 趋势中首根未创新高(多头)/新低(空头)的K线，标志动能首次衰竭
- 3号K线: 从0号K线向前数3根的K线，其最低/最高价构成"动能底线"
- 动能底线特征: 惰性ratchet(只在新的0号K线形成时更新)，非每bar移动；这是动能底线与ATR trailing的核心区别
- 归零轴: DIF(快慢均线差)穿越零轴，配合价格贴近EMA52与多级别共振
- 实战要点: 动能底线被有效跌破=趋势确认结束，应立即离场(不应等ATR trail)

**假设**:
理论准确的"动能底线"作为出场，可解决kinetic_trail缺乏惯性的问题。kinetic_trail每bar更新(高频ratchet)在震荡市过早离场；理论底线只在0号K线形成时更新(低频ratchet)，应能持有更久捕捉趋势。已验证无效的kinetic_atr(ATR兜底)破坏惰性，本次用纯1d 0号K线→3号K线 ratchet无ATR兜底。

**改动**:
1. `kmt/indicators.py` 新增 `compute_kinetic_floor(df, cfg, lookback)`: 实现0号K线检测(high[i]<high[i-1] while close>ema52)+3号K线底线(low[i-lookback])+惰性ratchet(只上移)+floor<close[i]约束(防下跌时floor跳到当前价上方)
2. `kmt/indicators.py` 新增 `align_higher_floor(main_df, higher_df, cfg)`: 将1d floor通过close_time searchsorted对齐到4h(只用已收盘1d K线，防前视)。修复datetime ms/ns单位不匹配bug: `.astype('datetime64[ns]').view('int64')` 统一纳秒
3. `kmt/signals.py`: 在1d数据可用时，用aligned 1d floor覆盖4h floor(理论准确性，4h上0号K线每4h触发过频)
4. `kmt/backtest.py` 新增 `kinetic_floor` exit_mode: 入场stop=current 1d floor(fallback ATR)，ratchet用kf_long[i-1]；保留gap-down保护(open≤stop按open出场，避免不真实回报)
5. `config.yaml`: kinetic_floor_lookback=18(4h上3天)
6. `full_validate.py`: EXIT_MODES加入kinetic_floor对比

**验证结果** (9格walk-forward, 4h/lenient, BTC/ETH/SOL × 2024H1/2024H2/2025H1):

| mode | avg_net | avg_sharpe | positive | avg_trades |
|---|---|---|---|---|
| atr_spec | -6.04% | -0.48 | 3/9 | 9.8 |
| kinetic_trail (本重建基线) | -0.17% | -0.44 | 3/9 | 10.0 |
| kinetic_floor (新假设) | -5.84% | -1.77 | 2/9 | 19.1 |

kinetic_floor 9格明细:
- BTC 2024H1: -7.10%/-3.13/14trades (11 stop_gap)
- BTC 2024H2: +22.17%/0.68/10trades (优于kinetic_trail +16.41%)
- BTC 2025H1: +0.11%/0.07/25trades (远逊kinetic_trail +19.10%)
- ETH 2024H1: -6.16%/-2.52/8trades
- ETH 2024H2: -5.11%/-2.15/9trades (远逊kinetic_trail +23.48%)
- ETH 2025H1: -16.14%/-3.60/30trades (远逊kinetic_trail -4.18%)
- SOL 2024H1: -10.88%/-1.10/36trades
- SOL 2024H2: -27.01%/-3.85/23trades (远逊kinetic_trail -10.24%)
- SOL 2025H1: -2.45%/-0.32/17trades

**关键观察**:
1. kinetic_floor交易频率翻倍(19.1 vs 10.0 avg trades)，因1d floor被跌破触发stop_gap过早离场
2. 仅BTC 2024H2胜过kinetic_trail，其余8格全部劣化或持平
3. 根因: 1d 0号K线刚形成时floor=3天前low，与当前4h价接近→tight stop→4h正常波动即破底线
4. **基线警示**: 本次重建的kinetic_trail基线(-0.17%/-0.44/3正)与任务所述历史基线(+4.22%/0.48/6正)显著不符。环境完全回滚后从零自举的spec-compliant实现可能存在细节差异(标定quantile/信号细节/数据范围)，需后续轮次排查

**决策**: ROLLBACK kinetic_floor改动
- 净-5.84% < 基线4.22% AND sharpe-1.77 < 基线0.48 → 不达标
- 即使对比本重建kinetic_trail(-0.17%/-0.44)，kinetic_floor仍显著劣化(-5.84%/-1.77) → 改动无效
- 将kinetic_floor从full_validate.py的EXIT_MODES移除(代码保留供未来参考)
- signals.py中1d floor覆盖4h floor的代码保留(无害，因kinetic_trail/atr_spec不读此列)

**下一步**:
优先排查基线不一致问题(本重建-0.17% vs 历史+4.22%)。可能方向:
1. 检查calibrate_thresholds的quantile(0.25/0.20)是否与历史一致
2. 检查signal_lenient是否过度依赖concordance(本重建严格含concordance，历史可能更松)
3. 检查walk-forward IS窗口长度(6个月)与OOS切片边界
4. 若基线对齐后仍劣于+4.22%，则提出新假设: 入场时机细化(MACD柱体斜率/DIF穿DEA时机)或新周期组合(1h+4h)
