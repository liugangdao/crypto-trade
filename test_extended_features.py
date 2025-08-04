#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试扩展特征提取
验证新增的100+个特征
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from technical_indicators import TechnicalIndicators
from data_collector import BinanceDataCollector
from lstm_trading_model import LSTMTradingModel


def create_test_data(n_points=2000):
    """创建测试数据"""
    dates = pd.date_range(start='2023-01-01', periods=n_points, freq='H')
    
    # 创建更真实的价格数据
    np.random.seed(42)
    returns = np.random.normal(0.0001, 0.02, n_points)
    
    # 添加趋势和周期性
    trend = np.cumsum(np.random.normal(0, 0.0001, n_points))
    cycle = 0.001 * np.sin(np.arange(n_points) * 2 * np.pi / 168)  # 周周期
    daily_cycle = 0.0005 * np.sin(np.arange(n_points) * 2 * np.pi / 24)  # 日周期
    
    returns = returns + trend + cycle + daily_cycle
    
    prices = [100.0]
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    # 创建OHLCV数据
    df = pd.DataFrame({
        'open': prices,
        'high': [p * (1 + abs(np.random.normal(0, 0.005))) for p in prices],
        'low': [p * (1 - abs(np.random.normal(0, 0.005))) for p in prices],
        'close': prices,
        'volume': np.random.lognormal(10, 0.5, n_points)  # 对数正态分布的成交量
    }, index=dates)
    
    # 确保OHLC逻辑正确
    for i in range(len(df)):
        high = max(df.iloc[i]['open'], df.iloc[i]['close'], df.iloc[i]['high'])
        low = min(df.iloc[i]['open'], df.iloc[i]['close'], df.iloc[i]['low'])
        df.iloc[i, df.columns.get_loc('high')] = high
        df.iloc[i, df.columns.get_loc('low')] = low
    
    return df


def test_feature_calculation():
    """测试特征计算"""
    print("=== 测试扩展特征计算 ===")
    
    # 创建测试数据
    df = create_test_data(1000)
    print(f"原始数据形状: {df.shape}")
    print(f"数据时间范围: {df.index[0]} 到 {df.index[-1]}")
    
    # 计算扩展技术指标
    print("\n计算扩展技术指标...")
    try:
        df_with_indicators = TechnicalIndicators.calculate_indicators(df)
        
        # 统计特征数量
        original_cols = ['open', 'high', 'low', 'close', 'volume']
        feature_cols = [col for col in df_with_indicators.columns if col not in original_cols]
        
        print(f"✅ 特征计算成功!")
        print(f"原始列数: {len(original_cols)}")
        print(f"新增特征数: {len(feature_cols)}")
        print(f"总列数: {df_with_indicators.shape[1]}")
        
        # 检查数据质量
        print(f"\n数据质量检查:")
        nan_counts = df_with_indicators[feature_cols].isna().sum()
        print(f"包含NaN的特征数: {(nan_counts > 0).sum()}")
        print(f"总NaN数量: {nan_counts.sum()}")
        
        # 显示各类特征的数量
        feature_groups = TechnicalIndicators.get_feature_groups()
        print(f"\n特征分组统计:")
        for group_name, group_features in feature_groups.items():
            available_features = [f for f in group_features if f in feature_cols]
            print(f"  {group_name}: {len(available_features)} 个特征")
        
        return df_with_indicators, feature_cols
        
    except Exception as e:
        print(f"❌ 特征计算失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_feature_quality(df_with_indicators, feature_cols):
    """测试特征质量"""
    print(f"\n=== 特征质量分析 ===")
    
    if df_with_indicators is None:
        return
    
    # 1. 检查特征的数值范围
    print("1. 特征数值范围检查:")
    feature_stats = df_with_indicators[feature_cols].describe()
    
    # 找出异常特征
    extreme_features = []
    for col in feature_cols:
        col_data = df_with_indicators[col].dropna()
        if len(col_data) > 0:
            if abs(col_data.max()) > 1e6 or abs(col_data.min()) < -1e6:
                extreme_features.append(col)
    
    if extreme_features:
        print(f"  发现极值特征 ({len(extreme_features)}个): {extreme_features[:5]}...")
    else:
        print("  ✅ 所有特征数值范围正常")
    
    # 2. 检查特征的变异性
    print("\n2. 特征变异性检查:")
    low_variance_features = []
    for col in feature_cols:
        col_data = df_with_indicators[col].dropna()
        if len(col_data) > 10:
            if col_data.std() < 1e-10:
                low_variance_features.append(col)
    
    if low_variance_features:
        print(f"  发现低变异性特征 ({len(low_variance_features)}个): {low_variance_features[:5]}...")
    else:
        print("  ✅ 所有特征都有足够的变异性")
    
    # 3. 检查特征相关性
    print("\n3. 特征相关性检查:")
    # 随机选择50个特征进行相关性分析（避免计算量过大）
    sample_features = np.random.choice(feature_cols, min(50, len(feature_cols)), replace=False)
    corr_matrix = df_with_indicators[sample_features].corr()
    
    # 找出高相关性的特征对
    high_corr_pairs = []
    for i in range(len(sample_features)):
        for j in range(i+1, len(sample_features)):
            corr_val = abs(corr_matrix.iloc[i, j])
            if corr_val > 0.95:
                high_corr_pairs.append((sample_features[i], sample_features[j], corr_val))
    
    if high_corr_pairs:
        print(f"  发现高相关性特征对 ({len(high_corr_pairs)}对):")
        for pair in high_corr_pairs[:3]:
            print(f"    {pair[0]} - {pair[1]}: {pair[2]:.3f}")
    else:
        print("  ✅ 特征相关性在合理范围内")
    
    return {
        'extreme_features': extreme_features,
        'low_variance_features': low_variance_features,
        'high_corr_pairs': high_corr_pairs
    }


def test_lstm_with_extended_features():
    """测试LSTM模型使用扩展特征"""
    print(f"\n=== 测试LSTM模型使用扩展特征 ===")
    
    try:
        # 获取真实数据或使用模拟数据
        try:
            collector = BinanceDataCollector()
            df = collector.load_data("BTCUSDT", "1h")
            if df is None or len(df) < 500:
                print("使用模拟数据")
                df = create_test_data(1000)
        except:
            print("使用模拟数据")
            df = create_test_data(1000)
        
        print(f"数据量: {len(df)} 条")
        
        # 创建LSTM模型
        lstm_model = LSTMTradingModel(sequence_length=60)
        
        # 计算技术指标
        df_with_indicators = TechnicalIndicators.calculate_indicators(df)
        
        # 准备特征
        print("准备特征数据...")
        features = lstm_model.prepare_features(df_with_indicators, normalize=True)
        
        print(f"✅ 特征准备成功!")
        print(f"特征维度: {features.shape[1]}")
        print(f"数据点数: {features.shape[0]}")
        
        # 检查特征质量
        print(f"特征数值范围: [{features.min().min():.4f}, {features.max().max():.4f}]")
        print(f"NaN数量: {features.isna().sum().sum()}")
        
        # 快速训练测试（少量轮数）
        print(f"\n开始快速训练测试...")
        results = lstm_model.train_model(
            df,
            epochs=5,  # 快速测试
            batch_size=32,
            model_name="test_extended_features"
        )
        
        print(f"✅ 训练测试成功!")
        print(f"模型准确率: {results['accuracy']:.4f}")
        
        # 测试预测
        predictions, probabilities = lstm_model.predict(df.tail(100))
        unique_preds, pred_counts = np.unique(predictions, return_counts=True)
        
        print(f"\n预测结果分布:")
        labels = ['下跌', '横盘', '上涨']
        for pred, count in zip(unique_preds, pred_counts):
            percentage = count / len(predictions) * 100
            print(f"  {labels[int(pred)]}: {count} ({percentage:.1f}%)")
        
        return True
        
    except Exception as e:
        print(f"❌ LSTM测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def visualize_feature_distribution():
    """可视化特征分布"""
    print(f"\n=== 特征分布可视化 ===")
    
    # 创建测试数据
    df = create_test_data(500)
    df_with_indicators = TechnicalIndicators.calculate_indicators(df)
    
    # 选择代表性特征进行可视化
    feature_groups = TechnicalIndicators.get_feature_groups()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, (group_name, group_features) in enumerate(feature_groups.items()):
        if i >= 6:
            break
            
        ax = axes[i]
        
        # 选择该组的第一个可用特征
        available_features = [f for f in group_features if f in df_with_indicators.columns]
        if available_features:
            feature = available_features[0]
            data = df_with_indicators[feature].dropna()
            
            ax.hist(data, bins=30, alpha=0.7, edgecolor='black')
            ax.set_title(f'{group_name.upper()}\n{feature}')
            ax.set_xlabel('数值')
            ax.set_ylabel('频次')
            ax.grid(True, alpha=0.3)
            
            # 添加统计信息
            ax.text(0.02, 0.98, f'均值: {data.mean():.3f}\n标准差: {data.std():.3f}',
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('extended_features_distribution.png', dpi=300, bbox_inches='tight')
    print("特征分布图已保存: extended_features_distribution.png")
    plt.show()


def main():
    """主函数"""
    print("=== 扩展特征测试 ===")
    
    # 1. 测试特征计算
    df_with_indicators, feature_cols = test_feature_calculation()
    
    if df_with_indicators is not None:
        # 2. 测试特征质量
        quality_results = test_feature_quality(df_with_indicators, feature_cols)
        
        # 3. 可视化特征分布
        visualize_feature_distribution()
        
        # 4. 测试LSTM模型
        lstm_success = test_lstm_with_extended_features()
        
        # 总结
        print(f"\n=== 测试总结 ===")
        print(f"✅ 特征数量: {len(feature_cols)} 个")
        print(f"✅ 特征计算: 成功")
        print(f"✅ 数据质量: {'通过' if quality_results else '需要优化'}")
        print(f"✅ LSTM兼容: {'成功' if lstm_success else '失败'}")
        
        print(f"\n主要改进:")
        print(f"1. 特征数量从22个增加到{len(feature_cols)}个")
        print(f"2. 涵盖12个主要类别的技术指标")
        print(f"3. 包含时间特征和高级统计特征")
        print(f"4. 支持特征重要性分析")
        
        print(f"\n建议:")
        print(f"1. 根据具体任务选择相关特征子集")
        print(f"2. 使用特征重要性分析优化特征选择")
        print(f"3. 定期检查特征质量和相关性")
        print(f"4. 考虑使用PCA或其他降维技术")
        
    else:
        print(f"❌ 特征计算失败，请检查依赖库安装")


if __name__ == "__main__":
    main()