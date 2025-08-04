# LSTM模型使用指南

本指南详细介绍如何在加密货币交易预测系统中使用LSTM深度学习模型。

## 目录
1. [LSTM模型简介](#lstm模型简介)
2. [环境准备](#环境准备)
3. [快速开始](#快速开始)
4. [详细配置](#详细配置)
5. [性能优化](#性能优化)
6. [模型比较](#模型比较)
7. [常见问题](#常见问题)

## LSTM模型简介

LSTM (Long Short-Term Memory) 是一种特殊的循环神经网络，特别适合处理时间序列数据。在交易预测中，LSTM的优势包括：

- **时序建模**: 能够捕捉价格数据中的时间依赖关系
- **长期记忆**: 可以记住较长时间前的重要信息
- **非线性映射**: 能够学习复杂的价格模式
- **自动特征提取**: 减少手工特征工程的需要

## 环境准备

### 1. 安装依赖
```bash
pip install torch torchvision
pip install -r requirements.txt
```

### 2. GPU支持 (可选但推荐)
如果有NVIDIA GPU，安装CUDA版本的PyTorch：
```bash
# 查看CUDA版本
nvidia-smi

# 安装对应版本的PyTorch (以CUDA 11.8为例)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. 验证安装
```python
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU设备: {torch.cuda.get_device_name(0)}")
```

## 快速开始

### 方法1: 使用快速启动脚本
```bash
python lstm_quick_start.py
```

这个脚本会自动：
1. 切换到LSTM模型
2. 采集数据
3. 训练LSTM模型
4. 运行回测
5. 生成预测

### 方法2: 使用交互式界面
```bash
python start.py
```

然后按照以下步骤：
1. 选择 "10. 切换模型类型"
2. 选择 "2. lstm"
3. 选择 "1. 快速开始"

### 方法3: 使用命令行
```bash
# 切换到LSTM模型
python main_orchestrator.py --action switch --model-type lstm

# 运行完整流程
python main_orchestrator.py --action full --symbol BTCUSDT --interval 1h --days 60
```

## 详细配置

### 1. 配置文件设置

在 `config.json` 中配置LSTM参数：

```json
{
  "model": {
    "type": "lstm",
    "lstm": {
      "sequence_length": 60,      // 序列长度，使用过去60个时间点
      "epochs": 50,               // 训练轮数
      "batch_size": 32,           // 批次大小
      "learning_rate": 0.001,     // 学习率
      "model_dir": "lstm_models"  // 模型保存目录
    }
  }
}
```

### 2. 参数说明

| 参数 | 说明 | 推荐值 | 影响 |
|------|------|--------|------|
| `sequence_length` | 输入序列长度 | 60-120 | 更长的序列可以捕捉更长期的依赖，但增加计算量 |
| `epochs` | 训练轮数 | 30-100 | 更多轮数可能提高准确率，但有过拟合风险 |
| `batch_size` | 批次大小 | 16-64 | 较大批次训练更稳定，但需要更多内存 |
| `learning_rate` | 学习率 | 0.0001-0.01 | 较小学习率训练更稳定，但收敛较慢 |

### 3. 数据要求

LSTM模型对数据有特殊要求：

- **最小数据量**: 至少需要 `sequence_length + 100` 条数据
- **推荐数据量**: 2000+ 条数据以获得更好效果
- **数据质量**: 确保数据连续，无大量缺失值

```python
# 检查数据量
from data_collector import BinanceDataCollector

collector = BinanceDataCollector()
df = collector.load_data("BTCUSDT", "1h")

print(f"数据量: {len(df)} 条")
print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")

# LSTM最小需求检查
sequence_length = 60
min_required = sequence_length + 100
if len(df) < min_required:
    print(f"警告: 数据量不足，需要至少 {min_required} 条数据")
```

## 性能优化

### 1. GPU加速

确保使用GPU训练：
```python
from lstm_trading_model import LSTMTradingModel

# 检查设备
model = LSTMTradingModel()
print(f"使用设备: {model.device}")

# 如果有GPU但未使用，手动指定
import torch
if torch.cuda.is_available():
    device = torch.device('cuda')
    model = LSTMTradingModel(device=device)
```

### 2. 内存优化

对于大数据集，可以调整批次大小：
```json
{
  "model": {
    "lstm": {
      "batch_size": 16,  // 减少批次大小以节省内存
      "sequence_length": 30  // 减少序列长度
    }
  }
}
```

### 3. 训练时间优化

快速测试时可以减少训练轮数：
```python
# 快速训练配置
quick_config = {
    "epochs": 20,
    "batch_size": 64,
    "learning_rate": 0.002
}
```

## 模型比较

### 1. 自动比较

使用内置比较工具：
```bash
python main_orchestrator.py --action compare --symbol BTCUSDT --epochs 30
```

### 2. 手动比较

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

# 显示结果
comparison.print_comparison_summary()
comparison.plot_comparison(df)
```

### 3. 比较指标

系统会比较以下指标：
- **预测准确率**: 模型预测的准确程度
- **回测收益率**: 策略的总收益
- **夏普比率**: 风险调整后的收益
- **最大回撤**: 最大损失幅度
- **交易频率**: 交易次数和胜率

## 常见问题

### Q1: LSTM训练很慢怎么办？
**A**: 
- 确保安装了GPU版本的PyTorch
- 减少序列长度和训练轮数
- 增加批次大小
- 使用更少的数据进行快速测试

### Q2: 内存不足错误
**A**:
- 减少批次大小 (batch_size)
- 减少序列长度 (sequence_length)
- 关闭其他占用内存的程序
- 使用CPU训练 (虽然较慢)

### Q3: LSTM效果不如传统模型
**A**:
- 增加数据量 (LSTM需要更多数据)
- 调整网络结构参数
- 增加训练轮数
- 检查数据质量
- 尝试不同的序列长度

### Q4: 如何保存和加载LSTM模型？
**A**:
```python
# 训练后自动保存
results = lstm_model.train_model(df, model_name="my_lstm_model")

# 手动加载
lstm_model = LSTMTradingModel()
lstm_model.load_model("my_lstm_model")

# 进行预测
predictions, probabilities = lstm_model.predict(df)
```

### Q5: 如何调整LSTM网络结构？
**A**:
修改 `lstm_trading_model.py` 中的 `LSTMModel` 类：
```python
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, num_classes=3, dropout=0.2):
        # 调整 hidden_size, num_layers, dropout 等参数
```

### Q6: 训练过程中如何监控？
**A**:
训练过程会显示：
- 每10轮的损失和准确率
- 早停信息
- 学习率调整信息
- 最终的验证结果

### Q7: 如何处理过拟合？
**A**:
- 增加Dropout比例
- 减少网络层数
- 使用更多训练数据
- 启用早停机制 (已默认启用)
- 减少训练轮数

## 最佳实践

1. **数据准备**: 确保至少有2000条高质量数据
2. **参数调优**: 从小参数开始，逐步调整
3. **模型验证**: 使用时间序列分割验证，避免数据泄露
4. **定期重训**: 市场环境变化时重新训练模型
5. **风险控制**: 结合传统风控方法，不完全依赖模型预测

## 进阶使用

### 1. 自定义网络结构
修改 `LSTMModel` 类来实现自定义架构

### 2. 集成其他深度学习模型
可以添加GRU、Transformer等其他模型

### 3. 多时间框架融合
结合不同时间间隔的数据进行预测

### 4. 特征工程
在LSTM输入前添加更多技术指标特征

---

更多问题请查看项目文档或提交Issue。