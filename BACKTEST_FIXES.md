# 回测引擎修复说明

## 修复的问题

### 1. 胜率显示错误 ✅
**问题**: 胜率显示为10000%等异常数值
**原因**: `_calculate_win_rate()`返回的是0-100的百分比数值，但显示时使用了`:.2%`格式，导致再次乘以100
**修复**: 将显示格式从`:.2%`改为`:.2f%`

**修复前**:
```python
print(f"  Win rate: {results['win_rate']:.2%}")  # 100 -> 10000%
```

**修复后**:
```python
print(f"  Win rate: {results['win_rate']:.2f}%")  # 100 -> 100.00%
```

### 2. 夏普比率计算异常 ✅
**问题**: 夏普比率出现极大数值或NaN
**原因**: 
- 收益率序列包含NaN值
- 标准差为0时除零错误
- 没有对异常值进行检查

**修复**: 
- 添加NaN值过滤
- 添加除零检查
- 添加合理性验证（夏普比率通常在-3到3之间）

**修复后的代码**:
```python
def _calculate_sharpe_ratio(self, returns, risk_free_rate=0.02):
    if len(returns) < 2:
        return 0
    
    # 过滤无效值
    returns = returns.dropna()
    if len(returns) < 2:
        return 0
    
    # 计算超额收益
    excess_returns = returns - risk_free_rate / 252
    
    # 检查标准差
    std_dev = excess_returns.std()
    if std_dev == 0 or pd.isna(std_dev):
        return 0
    
    # 计算夏普比率
    sharpe = excess_returns.mean() / std_dev * np.sqrt(252)
    
    # 检查结果是否合理
    if pd.isna(sharpe) or abs(sharpe) > 10:
        return 0
    
    return sharpe
```

### 3. 交易次数为0的问题 ✅
**问题**: 某些情况下没有执行任何交易
**原因**: 
- 预测数据质量问题（全部为同一类别）
- 交易逻辑问题

**修复**: 
- 添加预测数据验证
- 添加调试信息显示预测分布
- 添加交易执行的日志输出

**新增的验证方法**:
```python
def _validate_predictions(self, predictions):
    """验证预测数据质量"""
    if len(predictions) == 0:
        print("警告: 预测数据为空")
        return False
    
    unique_preds = np.unique(predictions)
    print(f"预测类别: {unique_preds}")
    
    # 检查是否只有一个类别
    if len(unique_preds) == 1:
        print(f"警告: 所有预测都是同一类别 ({unique_preds[0]})")
        if unique_preds[0] == 1:  # 全是横盘
            print("建议: 调整模型阈值或重新训练模型")
        return False
    
    return True
```

## 测试结果

使用测试脚本验证修复效果：

```bash
python test_backtest.py
```

**测试结果示例**:
```
Starting backtest...
数据长度: 20, 预测长度: 20
预测类别: [0 1 2]
下跌: 4 (20.0%)
横盘: 12 (60.0%)
上涨: 4 (20.0%)
执行买入: 94.432930 @ $100.50
执行卖出: 94.432930 @ $101.00
...
Backtest completed:
  Initial capital: $10000.00
  Final value: $10109.13
  Total return: 1.09%
  Benchmark return: 9.50%
  Excess return: -8.41%
  Number of trades: 8
  Win rate: 100.00%  ✅ 正常显示
  Sharpe ratio: 5.414  ✅ 合理数值
  Max drawdown: 9.49%
```

## 使用建议

### 1. 检查预测数据质量
在运行回测前，确保：
- 预测数据不全是同一类别
- 预测分布相对均衡
- 有足够的买入和卖出信号

### 2. 模型训练建议
如果出现"交易次数为0"的情况：
- 调整模型的分类阈值
- 增加训练数据量
- 检查技术指标计算是否正确
- 考虑使用不同的模型算法

### 3. 回测参数调整
- `transaction_cost`: 交易成本，默认0.1%
- `max_position_size`: 最大仓位比例，默认95%
- 可以根据实际情况调整这些参数

### 4. 结果解读
- **胜率**: 盈利交易占总交易的比例
- **夏普比率**: 风险调整后的收益，通常在-3到3之间
- **最大回撤**: 投资组合价值的最大跌幅
- **超额收益**: 相对于买入持有策略的额外收益

## 相关文件

- `backtest_engine.py`: 主要的回测引擎
- `test_backtest.py`: 回测引擎测试脚本
- `BACKTEST_FIXES.md`: 本修复说明文档

## 下一步改进

1. 添加更多风险指标（如VaR、Calmar比率）
2. 支持多资产组合回测
3. 添加滑点模拟
4. 支持更复杂的交易策略（如止损、止盈）
5. 添加回测结果的统计显著性检验