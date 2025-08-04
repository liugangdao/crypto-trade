# 系统迁移指南

## 从原始版本迁移到模块化系统

原始的 `main.py` 文件已经重构为模块化架构，提供更好的可维护性和扩展性。

## 新系统架构

```
crypto-trading-system/
├── start.py                  # 交互式启动脚本 (推荐新用户)
├── main_orchestrator.py      # 主控制器 (命令行工具)
├── run_examples.py          # 使用示例
├── config.json              # 配置文件
├── data_collector.py        # 数据采集模块
├── technical_indicators.py  # 技术指标计算
├── trading_model.py         # 机器学习模型
├── backtest_engine.py       # 回测引擎
├── live_trading.py          # 实盘模拟
└── main.py                  # 原始版本 (兼容性保留)
```

## 迁移对照表

### 原始用法 → 新用法

| 原始功能 | 原始代码 | 新代码 |
|---------|---------|--------|
| 完整流程 | `main()` | `python start.py` 或 `orchestrator.run_full_pipeline()` |
| 数据采集 | `BinanceDataCollector()` | `from data_collector import BinanceDataCollector` |
| 技术指标 | `TechnicalIndicators.calculate_indicators()` | `from technical_indicators import TechnicalIndicators` |
| 模型训练 | `TradingModel().train_model()` | `from trading_model import TradingModel` |
| 策略回测 | `BacktestEngine().run_backtest()` | `from backtest_engine import BacktestEngine` |
| 实盘模拟 | `LiveTradingSimulator()` | `from live_trading import LiveTradingSimulator` |

### 配置迁移

原始版本的硬编码配置现在移到了 `config.json`:

```python
# 原始方式
proxy = {
    'http': 'http://127.0.0.1:20171',
    'https': 'http://127.0.0.1:20171'
}
collector = BinanceDataCollector(proxy=proxy)

# 新方式
# 在 config.json 中配置
{
  "proxy": {
    "enabled": true,
    "http": "http://127.0.0.1:20171",
    "https": "http://127.0.0.1:20171"
  }
}

# 代码中使用
orchestrator = TradingSystemOrchestrator()
```

## 推荐的使用方式

### 1. 新用户 - 交互式界面
```bash
python start.py
```

### 2. 命令行用户
```bash
# 运行完整流程
python main_orchestrator.py --action full --symbol BTCUSDT --days 30

# 分步执行
python main_orchestrator.py --action collect --days 90
python main_orchestrator.py --action train --symbol BTCUSDT
python main_orchestrator.py --action backtest --model latest
python main_orchestrator.py --action predict --symbol BTCUSDT
```

### 3. 编程用户
```python
from main_orchestrator import TradingSystemOrchestrator

# 初始化系统
orchestrator = TradingSystemOrchestrator()

# 运行完整流程
results = orchestrator.run_full_pipeline("BTCUSDT", "1h", 30)

# 或分步执行
orchestrator.step1_collect_data(["BTCUSDT"], ["1h"], 30)
orchestrator.step2_train_model("BTCUSDT", "1h")
orchestrator.step3_backtest("latest", "BTCUSDT", "1h")
orchestrator.step4_live_trading("latest", "BTCUSDT", "1h", 60)
```

### 4. 独立模块使用
```python
# 只使用数据采集
from data_collector import BinanceDataCollector
collector = BinanceDataCollector()
df = collector.get_or_update_data("BTCUSDT", "1h")

# 只使用模型
from trading_model import TradingModel
model = TradingModel()
model.load_model("my_model")
predictions, probs = model.predict(df)

# 只使用回测
from backtest_engine import BacktestEngine
backtest = BacktestEngine()
results = backtest.run_backtest(df, predictions)
```

## 新功能优势

### 1. 模块化设计
- 每个功能独立成模块
- 可以单独使用和测试
- 便于维护和扩展

### 2. 数据持久化
- 自动保存数据、模型和结果
- 支持增量更新
- 版本管理

### 3. 配置化管理
- 统一的配置文件
- 灵活的参数调整
- 环境适配

### 4. 更好的用户体验
- 交互式界面
- 命令行工具
- 详细的使用示例

### 5. 完整的工作流
- 每个步骤都可以独立执行
- 支持迭代优化
- 结果可视化

## 迁移步骤

### 步骤1: 备份原始代码
```bash
cp main.py main_original.py
```

### 步骤2: 安装依赖
```bash
pip install -r requirements.txt
```

### 步骤3: 配置系统
编辑 `config.json` 文件，设置代理、数据目录等。

### 步骤4: 测试新系统
```bash
python start.py
```
选择"快速开始"测试完整流程。

### 步骤5: 迁移自定义代码
如果您有自定义的功能，可以：
- 扩展相应的模块
- 修改配置文件
- 创建自定义策略

## 常见问题

### Q: 原始的main.py还能用吗？
A: 可以，但建议迁移到新系统。原始版本保留用于兼容性。

### Q: 数据会丢失吗？
A: 不会。新系统会自动检测和使用现有的数据文件。

### Q: 如何迁移已训练的模型？
A: 新系统的模型格式兼容，但建议重新训练以获得更好的性能。

### Q: 配置文件在哪里？
A: `config.json` 文件包含所有配置。首次运行会自动创建。

### Q: 如何添加新的技术指标？
A: 在 `technical_indicators.py` 中添加新的指标计算函数。

### Q: 如何自定义交易策略？
A: 修改 `backtest_engine.py` 中的交易逻辑，或创建新的策略模块。

## 获取帮助

1. 查看 `README.md` 了解详细使用说明
2. 运行 `python run_examples.py` 查看使用示例
3. 使用 `python main_orchestrator.py --help` 查看命令行选项
4. 每个模块都有详细的文档字符串

## 反馈和贡献

如果您在迁移过程中遇到问题，或有改进建议，欢迎提交Issue或Pull Request。