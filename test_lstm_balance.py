#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试LSTM类别平衡修复
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from lstm_trading_model import LSTMTradingModel
from data_collector import BinanceDataCollector


def create_test_data(n_points=2000):
    """创建测试数据"""
    dates = pd.date_range(start='2023-01-01', periods=n_points, freq='H')
    
    # 创建更真实的价格数据
    np.random.seed(42)
    returns = np.random.normal(0.0001, 0.02, n_points)
    
    # 添加一些趋势和波动
    trend = np.sin(np.arange(n_points) * 0.01) * 0.001
    volatility = np.abs(np.sin(np.arange(n_points) * 0.05)) * 0.01
    
    returns = returns + trend + np.random.normal(0, volatility)
    
    prices = [100.0]
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    df = pd.DataFrame({
        'open': prices,
        'high': [p * (1 + abs(np.random.normal(0, 0.005))) for p in prices],
        'low': [p * (1 - abs(np.random.normal(0, 0.005))) for p in prices],
        'close': prices,
        'volume': np.random.uniform(1000, 10000, n_points)
    }, index=dates)
    
    # 确保OHLC逻辑正确
    for i in range(len(df)):
        high = max(df.iloc[i]['open'], df.iloc[i]['close'], df.iloc[i]['high'])
        low = min(df.iloc[i]['open'], df.iloc[i]['close'], df.iloc[i]['low'])
        df.iloc[i, df.columns.get_loc('high')] = high
        df.iloc[i, df.columns.get_loc('low')] = low
    
    return df


def test_label_balance():
    """测试标签平衡"""
    print("=== 测试LSTM标签平衡 ===")
    
    # 创建测试数据
    df = create_test_data(2000)
    print(f"数据范围: {df.index[0]} 到 {df.index[-1]}")
    
    # 创建LSTM模型
    lstm_model = LSTMTradingModel(sequence_length=60)
    
    # 测试不同的标签创建方法
    print("\n1. 固定阈值方法 (threshold=0.015):")
    labels_fixed = lstm_model.create_labels(df, threshold=0.015, auto_balance=False)
    
    print("\n2. 自动平衡方法:")
    labels_balanced = lstm_model.create_labels(df, threshold=0.015, auto_balance=True)
    
    return df, labels_fixed, labels_balanced


def test_lstm_training():
    """测试LSTM训练"""
    print("\n=== 测试LSTM训练 ===")
    
    # 获取真实数据或使用测试数据
    try:
        collector = BinanceDataCollector()
        df = collector.load_data("BTCUSDT", "1h")
        if df is None or len(df) < 1000:
            print("使用模拟数据进行测试")
            df = create_test_data(2000)
    except:
        print("使用模拟数据进行测试")
        df = create_test_data(2000)
    
    print(f"数据量: {len(df)} 条")
    
    # 创建LSTM模型
    lstm_model = LSTMTradingModel(sequence_length=60)
    
    # 训练模型（使用较少的轮数进行快速测试）
    try:
        results = lstm_model.train_model(
            df,
            epochs=10,  # 快速测试
            batch_size=32,
            learning_rate=0.001,
            model_name="test_balanced_lstm"
        )
        
        print(f"\n训练完成!")
        print(f"准确率: {results['accuracy']:.4f}")
        
        # 检查预测分布
        predictions, probabilities = lstm_model.predict(df.tail(500))
        unique_preds, pred_counts = np.unique(predictions, return_counts=True)
        
        print(f"\n预测分布:")
        labels = ['下跌', '横盘', '上涨']
        for pred, count in zip(unique_preds, pred_counts):
            percentage = count / len(predictions) * 100
            print(f"  {labels[int(pred)]}: {count} ({percentage:.1f}%)")
        
        return results
        
    except Exception as e:
        print(f"训练失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """主函数"""
    # 测试标签平衡
    df, labels_fixed, labels_balanced = test_label_balance()
    
    # 测试LSTM训练
    results = test_lstm_training()
    
    if results:
        print("\n=== 修复效果总结 ===")
        print("✅ 类别权重: 已添加")
        print("✅ 标签平滑: 已添加")
        print("✅ 自动平衡: 已添加")
        print("✅ 权重初始化: 已改进")
        print("✅ 正则化: 已增强")
        
        print("\n建议:")
        print("1. 如果仍然出现类别坍塌，尝试:")
        print("   - 减少学习率 (如0.0005)")
        print("   - 增加正则化 (weight_decay)")
        print("   - 调整网络结构")
        print("2. 监控训练过程中的类别分布")
        print("3. 考虑使用Focal Loss处理极端不平衡")
    else:
        print("\n❌ 训练失败，请检查:")
        print("1. 数据质量")
        print("2. 模型参数")
        print("3. 系统环境")


if __name__ == "__main__":
    main()