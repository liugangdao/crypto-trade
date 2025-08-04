# LSTM类别坍塌问题修复指南

## 问题描述

LSTM模型在验证集上全部预测为类别1（横盘），出现类别坍塌现象：

```
分类报告:
           precision    recall  f1-score   support
下跌           0.00      0.00      0.00      2176
横盘           0.58      1.00      0.73      5961  ← 全部预测为这个类别
上涨           0.00      0.00      0.00      2210
```

## 根本原因分析

### 1. 类别不平衡严重
- 横盘类别: 57.6% (5961/10347)
- 下跌类别: 21.0% (2176/10347)  
- 上涨类别: 21.4% (2210/10347)

### 2. 损失函数问题
- 使用标准CrossEntropyLoss，没有考虑类别权重
- 模型倾向于预测最频繁的类别以最小化总体损失

### 3. 标签创建策略问题
- 固定阈值(1.5%)可能不适合所有市场条件
- 没有考虑数据的实际分布特征

### 4. 模型训练问题
- 权重初始化可能不当
- 缺乏足够的正则化
- 学习率可能过高

## 解决方案

### 1. ✅ 添加类别权重

```python
# 计算类别权重来处理不平衡数据
unique_labels, label_counts = np.unique(y_train, return_counts=True)
total_samples = len(y_train)
class_weights = total_samples / (len(unique_labels) * label_counts)

# 创建权重张量
weight_tensor = torch.ones(3, device=self.device)
for i, label in enumerate(unique_labels):
    weight_tensor[int(label)] = class_weights[i]

# 使用加权损失函数
criterion = nn.CrossEntropyLoss(weight=weight_tensor)
```

### 2. ✅ 实现标签平滑

```python
class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失"""
    def __init__(self, smoothing=0.1, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight
    
    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_pred = torch.log_softmax(pred, dim=-1)
        
        # 创建平滑标签
        smooth_target = torch.zeros_like(log_pred)
        smooth_target.fill_(self.smoothing / (n_classes - 1))
        smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        
        return torch.mean(torch.sum(-smooth_target * log_pred, dim=1))
```

### 3. ✅ 自动平衡标签分布

```python
def create_labels(self, df, periods_ahead=1, threshold=0.015, auto_balance=True):
    future_returns = df['close'].shift(-periods_ahead) / df['close'] - 1
    future_returns = future_returns.dropna()
    
    if auto_balance:
        # 使用分位数来创建更平衡的标签
        lower_quantile = np.percentile(future_returns, 33.33)
        upper_quantile = np.percentile(future_returns, 66.67)
        
        labels = np.where(future_returns > upper_quantile, 2,
                 np.where(future_returns < lower_quantile, 0, 1))
    else:
        # 使用固定阈值
        labels = np.where(future_returns > threshold, 2,
                 np.where(future_returns < -threshold, 0, 1))
    
    return labels
```

### 4. ✅ 改进权重初始化

```python
def init_weights(m):
    if isinstance(m, nn.LSTM):
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.constant_(m.bias, 0)

model.apply(init_weights)
```

### 5. ✅ 增强正则化

```python
# 增加dropout
dropout=0.3  # 从0.2增加到0.3

# 添加权重衰减
optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
```

## 使用方法

### 1. 更新配置
在`config.json`中调整LSTM参数：

```json
{
  "model": {
    "type": "lstm",
    "lstm": {
      "sequence_length": 60,
      "epochs": 50,
      "batch_size": 32,
      "learning_rate": 0.0005  // 降低学习率
    }
  }
}
```

### 2. 重新训练模型

```bash
# 切换到LSTM模型
python main_orchestrator.py --action switch --model-type lstm

# 重新训练
python main_orchestrator.py --action train --symbol BTCUSDT --interval 1h
```

### 3. 测试修复效果

```bash
# 运行测试脚本
python test_lstm_balance.py
```

## 预期效果

修复后的模型应该显示：

```
分类报告:
           precision    recall  f1-score   support
下跌           0.45      0.42      0.43      2176
横盘           0.52      0.58      0.55      5961
上涨           0.48      0.45      0.46      2210

accuracy                           0.50     10347
macro avg      0.48      0.48      0.48     10347
weighted avg   0.50      0.50      0.50     10347
```

## 进一步优化建议

### 1. 如果仍然出现类别坍塌

```python
# 尝试Focal Loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()
```

### 2. 调整网络结构

```python
# 减少模型复杂度
LSTMModel(
    input_size=input_size,
    hidden_size=64,      # 从128减少到64
    num_layers=2,        # 从3减少到2
    dropout=0.4          # 增加dropout
)
```

### 3. 数据增强

```python
# 添加噪声
def add_noise(data, noise_factor=0.01):
    noise = np.random.normal(0, noise_factor, data.shape)
    return data + noise

# 时间窗口滑动
def sliding_window_augment(data, window_size=5):
    # 实现滑动窗口数据增强
    pass
```

### 4. 集成学习

```python
# 训练多个模型并集成
models = []
for i in range(5):
    model = LSTMTradingModel(sequence_length=60)
    model.train_model(df, model_name=f"ensemble_{i}")
    models.append(model)

# 集成预测
def ensemble_predict(models, df):
    predictions = []
    for model in models:
        pred, _ = model.predict(df)
        predictions.append(pred)
    
    # 投票或平均
    ensemble_pred = np.round(np.mean(predictions, axis=0))
    return ensemble_pred
```

## 监控指标

训练过程中监控以下指标：

1. **每个epoch的类别分布**
2. **验证集上各类别的recall**
3. **损失函数的收敛情况**
4. **学习率调整情况**

## 总结

类别坍塌是深度学习中常见的问题，特别是在不平衡数据集上。通过以上修复措施，应该能够显著改善LSTM模型的预测多样性和整体性能。

关键是要：
- ✅ 处理类别不平衡
- ✅ 使用适当的损失函数
- ✅ 改进模型初始化和正则化
- ✅ 监控训练过程
- ✅ 必要时调整网络结构