#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
回测引擎测试脚本
用于验证回测逻辑是否正常工作
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from backtest_engine import BacktestEngine


def create_test_data(n_points=1000):
    """创建测试数据"""
    # 创建时间序列
    dates = pd.date_range(start='2023-01-01', periods=n_points, freq='H')
    
    # 创建模拟价格数据（随机游走）
    np.random.seed(42)
    returns = np.random.normal(0.0001, 0.02, n_points)  # 小幅随机波动
    prices = [100.0]  # 起始价格
    
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    # 创建OHLCV数据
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


def create_test_predictions(n_points=1000, strategy_type="trend"):
    """创建测试预测"""
    np.random.seed(42)
    
    if strategy_type == "trend":
        # 趋势跟踪策略：基于价格变化
        predictions = []
        for i in range(n_points):
            if i < 20:
                predictions.append(1)  # 初始横盘
            else:
                # 简单趋势判断
                rand = np.random.random()
                if rand < 0.3:
                    predictions.append(2)  # 上涨
                elif rand < 0.6:
                    predictions.append(0)  # 下跌
                else:
                    predictions.append(1)  # 横盘
        
    elif strategy_type == "random":
        # 随机策略
        predictions = np.random.choice([0, 1, 2], size=n_points, p=[0.3, 0.4, 0.3])
    
    elif strategy_type == "buy_hold":
        # 买入持有策略
        predictions = [2] + [1] * (n_points - 1)  # 第一个买入，其余持有
    
    else:
        # 默认：平衡分布
        predictions = np.random.choice([0, 1, 2], size=n_points, p=[0.33, 0.34, 0.33])
    
    return np.array(predictions)


def test_backtest_engine():
    """测试回测引擎"""
    print("=== 回测引擎测试 ===")
    
    # 创建测试数据
    print("1. 创建测试数据...")
    df = create_test_data(1000)
    print(f"数据范围: {df.index[0]} 到 {df.index[-1]}")
    print(f"价格范围: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    
    # 测试不同策略
    strategies = {
        "趋势跟踪": "trend",
        "随机交易": "random", 
        "买入持有": "buy_hold"
    }
    
    results_summary = []
    
    for strategy_name, strategy_type in strategies.items():
        print(f"\n2. 测试策略: {strategy_name}")
        
        # 创建预测
        predictions = create_test_predictions(len(df), strategy_type)
        
        # 运行回测
        backtest = BacktestEngine(initial_capital=10000)
        results = backtest.run_backtest(df, predictions, strategy_name=f"test_{strategy_type}")
        
        # 收集结果
        results_summary.append({
            '策略': strategy_name,
            '总收益率': f"{results['total_return']:.2%}",
            '基准收益率': f"{results['buy_hold_return']:.2%}",
            '超额收益': f"{results['excess_return']:.2%}",
            '交易次数': results['num_trades'],
            '胜率': f"{results['win_rate']:.1f}%",
            '夏普比率': f"{results['sharpe_ratio']:.3f}",
            '最大回撤': f"{results['max_drawdown']:.2%}"
        })
    
    # 显示结果对比
    print(f"\n=== 策略对比结果 ===")
    results_df = pd.DataFrame(results_summary)
    print(results_df.to_string(index=False))
    
    # 基准检查
    print(f"\n=== 基准检查 ===")
    buy_hold_return = (df['close'].iloc[-1] / df['close'].iloc[0]) - 1
    print(f"实际买入持有收益率: {buy_hold_return:.2%}")
    
    return results_summary


def test_edge_cases():
    """测试边界情况"""
    print(f"\n=== 边界情况测试 ===")
    
    # 测试1: 全部横盘预测
    print("1. 测试全部横盘预测...")
    df = create_test_data(100)
    predictions = np.ones(100)  # 全部横盘
    
    backtest = BacktestEngine(initial_capital=10000)
    results = backtest.run_backtest(df, predictions, strategy_name="all_hold")
    print(f"结果: 交易次数={results['num_trades']}, 收益率={results['total_return']:.2%}")
    
    # 测试2: 交替买卖
    print("\n2. 测试交替买卖...")
    predictions = np.array([2, 0] * 50)  # 交替买卖
    results = backtest.run_backtest(df, predictions, strategy_name="alternating")
    print(f"结果: 交易次数={results['num_trades']}, 收益率={results['total_return']:.2%}")
    
    # 测试3: 空预测数组
    print("\n3. 测试空预测...")
    try:
        predictions = np.array([])
        results = backtest.run_backtest(df, predictions, strategy_name="empty")
        print("空预测测试通过")
    except Exception as e:
        print(f"空预测测试失败: {e}")


if __name__ == "__main__":
    # 运行测试
    test_backtest_engine()
    test_edge_cases()
    
    print(f"\n=== 测试完成 ===")
    print("如果看到异常的夏普比率或交易次数，请检查:")
    print("1. 预测数据的分布是否合理")
    print("2. 模型是否正确训练")
    print("3. 技术指标计算是否正确")