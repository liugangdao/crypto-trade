# 加密货币交易预测系统

一个模块化的加密货币交易预测和回测系统，支持数据采集、技术指标计算、机器学习模型训练、策略回测和实盘模拟。

## 系统架构

系统采用模块化设计，每个模块都可以独立运行：

```
crypto-trading-system/
├── data_collector.py          # 数据采集模块
├── technical_indicators.py    # 技术指标计算模块
├── trading_model.py          # 机器学习模型模块
├── backtest_engine.py        # 回测引擎模块
├── live_trading.py           # 实盘模拟模块
├── main_orchestrator.py      # 主控制器
├── config.json               # 配置文件
├── requirements.txt          # 依赖包
├── data/                     # 数据存储目录
├── models/                   # 模型存储目录
├── backtest_results/         # 回测结果目录
└── live_results/             # 实盘模拟结果目录
```

## 功能特性

### 1. 数据采集 (data_collector.py)
- 从Binance API获取K线数据
- 支持批量下载多个交易对
- 本地数据缓存和管理
- 代理支持
- 数据完整性验证

### 2. 技术指标 (technical_indicators.py)
- 移动平均线 (SMA, EMA)
- MACD指标
- RSI相对强弱指数
- 布林带
- 随机指标 (KD)
- 威廉指标
- ADX趋势指标
- CCI商品通道指数
- 成交量指标

### 3. 机器学习模型
#### 传统模型 (trading_model.py)
- 随机森林分类器
- 梯度提升分类器
- 特征工程和标准化
- 模型保存和加载
- 三分类预测 (上涨/横盘/下跌)

#### LSTM深度学习模型 (lstm_trading_model.py)
- PyTorch实现的LSTM神经网络
- 时间序列建模，捕捉长期依赖关系
- 多层LSTM + 全连接层架构
- 早停和学习率调度
- GPU加速支持
- 序列长度可配置
- 模型版本管理

### 4. 回测引擎 (backtest_engine.py)
- 策略回测和性能分析
- 交易成本计算
- 风险指标计算 (夏普比率、最大回撤)
- 可视化图表
- 结果保存和比较
- 多策略对比

### 5. 实盘模拟 (live_trading.py)
- 实时数据获取和预测
- 模拟交易执行
- 投资组合管理
- 交易记录和分析
- 会话管理

### 6. 主控制器 (main_orchestrator.py)
- 统一的系统接口
- 配置管理
- 完整流程编排
- 命令行接口
- 系统状态监控

## 安装和配置

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

注意：TA-Lib需要单独安装，请参考官方文档。

### 2. 配置系统
编辑 `config.json` 文件：

```json
{
  "data": {
    "symbols": ["BTCUSDT", "ETHUSDT"],
    "intervals": ["1h"],
    "days_back": 90,
    "data_dir": "data"
  },
  "proxy": {
    "enabled": false,
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890"
  },
  "model": {
    "type": "traditional",
    "threshold": 0.0015,
    "test_size": 0.2,
    "model_dir": "models",
    "lstm": {
      "sequence_length": 60,
      "epochs": 50,
      "batch_size": 32,
      "learning_rate": 0.001,
      "model_dir": "lstm_models"
    }
  }
}
```

## 使用方法

### 方式1: 使用主控制器 (推荐)

#### 运行完整流程
```bash
python main_orchestrator.py --action full --symbol BTCUSDT --interval 1h --days 90
```

#### 分步执行
```bash
# 1. 数据采集
python main_orchestrator.py --action collect --days 90

# 2. 模型训练
python main_orchestrator.py --action train --symbol BTCUSDT --interval 1h

# 3. 策略回测
python main_orchestrator.py --action backtest --model latest --symbol BTCUSDT

# 4. 实盘模拟
python main_orchestrator.py --action live --model latest --duration 60

# 5. 快速预测
python main_orchestrator.py --action predict --symbol BTCUSDT

# 6. 查看系统状态
python main_orchestrator.py --action status

# 7. 模型比较
python main_orchestrator.py --action compare --symbol BTCUSDT --epochs 30

# 8. 切换模型类型
python main_orchestrator.py --action switch --model-type lstm
```

### LSTM模型使用

#### 快速开始LSTM
```bash
# 运行LSTM快速演示
python lstm_quick_start.py

# 或使用交互式界面
python start.py
# 选择 "10. 切换模型类型" -> "2. lstm"
```

#### 配置LSTM参数
在config.json中调整LSTM参数：
```json
{
  "model": {
    "type": "lstm",
    "lstm": {
      "sequence_length": 60,    // 序列长度，使用过去60个时间点
      "epochs": 50,             // 训练轮数
      "batch_size": 32,         // 批次大小
      "learning_rate": 0.001,   // 学习率
      "model_dir": "lstm_models"
    }
  }
}
```

#### LSTM vs 传统模型比较
```python
from model_comparison import ModelComparison

comparison = ModelComparison()
results = comparison.compare_models(
    df, 
    test_traditional=True, 
    test_lstm=True,
    lstm_sequence_length=60,
    epochs=30
)

# 显示比较结果
comparison.print_comparison_summary()
comparison.plot_comparison(df)
```

### 方式2: 独立模块使用

#### 数据采集
```python
from data_collector import BinanceDataCollector

# 初始化采集器
collector = BinanceDataCollector(proxy={'http': 'http://127.0.0.1:7890'})

# 获取数据
df = collector.get_or_update_data("BTCUSDT", "1h")

# 批量下载
from data_collector import batch_download_data
batch_download_data(["BTCUSDT", "ETHUSDT"], ["1h"], days_back=90)
```

#### 传统模型训练
```python
from trading_model import TradingModel
from data_collector import BinanceDataCollector

# 加载数据
collector = BinanceDataCollector()
df = collector.load_data("BTCUSDT", "1h")

# 训练传统模型
model = TradingModel()
results = model.train_model(df)

# 保存模型
model.save_model("my_model")
```

#### LSTM模型训练
```python
from lstm_trading_model import LSTMTradingModel

# 训练LSTM模型
lstm_model = LSTMTradingModel(sequence_length=60)
results = lstm_model.train_model(
    df, 
    epochs=50,
    batch_size=32,
    learning_rate=0.001
)

# 进行预测
predictions, probabilities = lstm_model.predict(df)
```

#### 策略回测
```python
from backtest_engine import BacktestEngine
from trading_model import TradingModel

# 加载模型和数据
model = TradingModel()
model.load_model("my_model")

# 进行预测
predictions, _ = model.predict(df)

# 运行回测
backtest = BacktestEngine(initial_capital=10000)
results = backtest.run_backtest(df, predictions)

# 绘制结果
backtest.plot_results(df, results)
```

#### 实盘模拟
```python
from live_trading import LiveTradingSimulator

# 初始化模拟器
simulator = LiveTradingSimulator(model_name="my_model")

# 运行模拟交易
results = simulator.simulate_trading("BTCUSDT", duration_minutes=60)

# 快速预测
from live_trading import quick_live_prediction
result = quick_live_prediction("BTCUSDT")
```

## 模型选择指南

### 传统机器学习模型 vs LSTM模型

| 特性 | 传统模型 | LSTM模型 |
|------|----------|----------|
| **训练速度** | 快 (几秒到几分钟) | 慢 (几分钟到几小时) |
| **数据需求** | 较少 (500+条) | 较多 (1000+条) |
| **内存使用** | 低 | 高 |
| **时序建模** | 基于特征工程 | 原生时序建模 |
| **可解释性** | 高 | 低 |
| **过拟合风险** | 中等 | 较高 |
| **适用场景** | 快速原型、特征明确 | 复杂时序、长期依赖 |

### 选择建议

**选择传统模型当:**
- 数据量有限 (< 1000条)
- 需要快速训练和部署
- 需要模型可解释性
- 计算资源有限
- 特征工程效果好

**选择LSTM模型当:**
- 数据量充足 (> 2000条)
- 有GPU加速条件
- 需要捕捉长期依赖关系
- 时序特征复杂
- 追求更高准确率

### 模型比较工具

使用内置的比较工具来评估两种模型：

```bash
# 命令行比较
python main_orchestrator.py --action compare --symbol BTCUSDT --epochs 30

# 交互式比较
python start.py
# 选择 "9. 模型比较"
```

比较指标包括：
- 预测准确率
- 回测收益率
- 夏普比率
- 最大回撤
- 交易次数和胜率

## 系统特点

### 1. 模块化设计
- 每个模块功能独立
- 可以单独运行和测试
- 便于维护和扩展

### 2. 双模型支持
- 传统机器学习模型 (随机森林、梯度提升)
- 深度学习LSTM模型 (PyTorch实现)
- 一键切换和比较

### 3. 数据持久化
- 自动保存数据、模型和结果
- 支持增量更新
- 版本管理和历史记录

### 4. 配置化管理
- 统一的配置文件
- 灵活的参数调整
- 环境适配

### 5. 完整的工作流
- 数据采集 → 模型训练 → 回测验证 → 实盘模拟
- 每个步骤都可以独立执行
- 支持迭代优化

### 6. 可视化分析
- 价格走势图
- 交易信号标记
- 收益曲线对比
- 回撤分析
- 模型性能比较图表

## 注意事项

1. **API限制**: Binance API有请求频率限制，建议合理设置请求间隔
2. **代理配置**: 如需使用代理，请在配置文件中正确设置
3. **数据质量**: 确保数据完整性，避免缺失数据影响模型训练
4. **LSTM要求**: LSTM模型需要更多数据和计算资源，建议至少2000条数据
5. **GPU加速**: 安装CUDA版本的PyTorch可以显著加速LSTM训练
6. **风险提示**: 本系统仅用于学习和研究，实际交易请谨慎
7. **模型更新**: 定期重新训练模型以适应市场变化

## 扩展功能

系统支持以下扩展：

1. **新增技术指标**: 在 `technical_indicators.py` 中添加
2. **新增模型算法**: 在 `trading_model.py` 中扩展
3. **自定义策略**: 修改 `backtest_engine.py` 中的交易逻辑
4. **新增数据源**: 扩展 `data_collector.py` 支持其他交易所
5. **实盘接口**: 将 `live_trading.py` 连接到真实交易API

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request来改进系统。