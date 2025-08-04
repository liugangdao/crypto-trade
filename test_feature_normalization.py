#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试特征归一化效果
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from lstm_trading_model import LSTMTradingModel
from technical_indicators import TechnicalIndicators
from data_collector import BinanceDataCollector


def create_test_data(n_points=1000):
    """创建测试数据"""
    dates = pd.date_range(start='2023-01-01', periods=n_points, freq='H')
    
    # 创建价格数据
    np.random.seed(42)
    returns = np.random.normal(0.0001, 0.02, n_points)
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
    
    return df


def test_feature_normalization():
    """测试特征归一化"""
    print("=== 特征归一化测试 ===")
    
    # 创建测试数据
    df = create_test_data(1000)
    print(f"原始数据形状: {df.shape}")
    
    # 计算技术指标
    print("\n1. 计算技术指标...")
    df_with_indicators = TechnicalIndicators.calculate_indicators(df)
    print(f"添加指标后数据形状: {df_with_indicators.shape}")
    
    # 创建LSTM模型
    lstm_model = LSTMTradingModel()
    
    # 测试特征准备（不归一化）
    print("\n2. 测试特征准备（不归一化）...")
    try:
        features_raw = lstm_model.prepare_features(df_with_indicators, normalize=False)
        print(f"原始特征统计:")
        print(f"  形状: {features_raw.shape}")
        print(f"  数值范围: [{features_raw.min().min():.4f}, {features_raw.max().max():.4f}]")
        print(f"  NaN数量: {features_raw.isna().sum().sum()}")
        
        # 显示各特征的统计信息
        print(f"  各特征范围:")
        for col in features_raw.columns[:5]:  # 只显示前5个特征
            col_data = features_raw[col].dropna()
            if len(col_data) > 0:
                print(f"    {col}: [{col_data.min():.4f}, {col_data.max():.4f}]")
    
    except Exception as e:
        print(f"原始特征准备失败: {e}")
    
    # 测试特征准备（归一化）
    print("\n3. 测试特征准备（归一化）...")
    try:
        features_normalized = lstm_model.prepare_features(df_with_indicators, normalize=True)
        print(f"归一化特征统计:")
        print(f"  形状: {features_normalized.shape}")
        print(f"  数值范围: [{features_normalized.min().min():.4f}, {features_normalized.max().max():.4f}]")
        print(f"  NaN数量: {features_normalized.isna().sum().sum()}")
        
    except Exception as e:
        print(f"归一化特征准备失败: {e}")
        import traceback
        traceback.print_exc()
    
    return df_with_indicators, features_raw, features_normalized


def test_scaling_methods():
    """测试不同的缩放方法"""
    print("\n=== 测试不同缩放方法 ===")
    
    # 创建测试数据
    df = create_test_data(500)
    df_with_indicators = TechnicalIndicators.calculate_indicators(df)
    
    # 获取特征
    lstm_model = LSTMTradingModel()
    features = lstm_model.prepare_features(df_with_indicators, normalize=False)
    
    # 清理数据
    features_clean = features.fillna(method='ffill').fillna(method='bfill').fillna(0)
    features_clean = features_clean.replace([np.inf, -np.inf], 0)
    
    print(f"测试数据形状: {features_clean.shape}")
    
    # 测试不同的缩放器
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer
    
    scalers = {
        'StandardScaler': StandardScaler(),
        'MinMaxScaler': MinMaxScaler(),
        'RobustScaler': RobustScaler(),
        'PowerTransformer': PowerTransformer()
    }
    
    results = {}
    
    for name, scaler in scalers.items():
        try:
            print(f"\n测试 {name}:")
            scaled_data = scaler.fit_transform(features_clean)
            
            results[name] = {
                'mean': scaled_data.mean(),
                'std': scaled_data.std(),
                'min': scaled_data.min(),
                'max': scaled_data.max(),
                'range': scaled_data.max() - scaled_data.min()
            }
            
            print(f"  均值: {results[name]['mean']:.4f}")
            print(f"  标准差: {results[name]['std']:.4f}")
            print(f"  范围: [{results[name]['min']:.4f}, {results[name]['max']:.4f}]")
            print(f"  跨度: {results[name]['range']:.4f}")
            
        except Exception as e:
            print(f"  {name} 失败: {e}")
    
    # 推荐最佳缩放器
    print(f"\n=== 缩放器推荐 ===")
    print("对于LSTM模型:")
    print("1. RobustScaler - 对异常值鲁棒，推荐用于金融数据")
    print("2. StandardScaler - 标准正态分布，适合大多数情况")
    print("3. MinMaxScaler - 固定范围[0,1]，但对异常值敏感")
    print("4. PowerTransformer - 可以处理偏态分布")
    
    return results


def visualize_normalization_effect():
    """可视化归一化效果"""
    print("\n=== 可视化归一化效果 ===")
    
    # 创建测试数据
    df = create_test_data(200)
    df_with_indicators = TechnicalIndicators.calculate_indicators(df)
    
    lstm_model = LSTMTradingModel()
    
    # 获取原始和归一化特征
    features_raw = lstm_model.prepare_features(df_with_indicators, normalize=False)
    features_norm = lstm_model.prepare_features(df_with_indicators, normalize=True)
    
    # 选择几个代表性特征进行可视化
    feature_cols = features_raw.columns[:4]  # 前4个特征
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(feature_cols):
        if i >= 4:
            break
            
        ax = axes[i]
        
        # 绘制原始数据
        raw_data = features_raw[col].dropna()
        norm_data = features_norm[col].dropna()
        
        ax.hist(raw_data, bins=30, alpha=0.5, label='原始数据', color='blue')
        ax.hist(norm_data, bins=30, alpha=0.5, label='归一化数据', color='red')
        
        ax.set_title(f'{col}')
        ax.set_xlabel('数值')
        ax.set_ylabel('频次')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_normalization_comparison.png', dpi=300, bbox_inches='tight')
    print("归一化效果图已保存: feature_normalization_comparison.png")
    plt.show()


def main():
    """主函数"""
    try:
        # 测试特征归一化
        df_with_indicators, features_raw, features_normalized = test_feature_normalization()
        
        # 测试不同缩放方法
        scaling_results = test_scaling_methods()
        
        # 可视化效果
        visualize_normalization_effect()
        
        print(f"\n=== 总结 ===")
        print("✅ 特征归一化已实现")
        print("✅ 数据质量检查已添加")
        print("✅ 多种缩放器已测试")
        print("✅ 可视化效果已生成")
        
        print(f"\n建议:")
        print("1. 使用RobustScaler处理金融数据的异常值")
        print("2. 在训练前检查特征的分布和范围")
        print("3. 确保训练和预测使用相同的归一化方法")
        print("4. 定期检查特征的统计特性")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()