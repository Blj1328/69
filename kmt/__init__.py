"""KMT (Kinetic Momentum Theory) package.

宋健毅 K线动能理论 量化交易实现。
子模块:
  - indicators: 动能指标(MACD/DIF/DEA/HIST/EMA52/ATR/ADX) + zero_axis_pattern + calibrate_thresholds
  - risk: RiskConfig / compute_stop / compute_take_profit / apply_cost
  - signals: strict/lenient 信号链 + 多级别共振对齐(防前视)
  - backtest: pending_signal + 多种 exit_mode
  - data: DataFetcher 币安K线抓取
  - config: build_components 从 yaml 加载配置
"""
