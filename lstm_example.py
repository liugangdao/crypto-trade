#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM模型使用示例
演示如何使用LSTM模型进行交易预测
"""

from data_collector import BinanceDataCollector
from lstm_trading_model import LSTMTradingModel
from backtest_engine import BacktestEngine
from model_comparison import ModelComparison


def main():
    print("=== LSTM交易模型示例 ===")
    
    # 1. 获取数据
    print("1. 获取数据...")
    collector = BinanceDataCollector()
    df = collector.get_klines(symbol="BTCUSDT", interval="1h", limit=2000)
    
    if df is None:
        print("获取数据失败")
        return
    
    print(f"数据获取成功: {len(df)} 行")
    
    # 2. 训练LSTM模型
    print("\n2. 训练LSTM模型...")
    lstm_model = LSTMTradingModel(sequence_length=60)
    
    try:
        results = lstm_model.train_model(
            df, 
            epochs=30,  # 可以根据需要调整
            batch_size=32,
            threshold=0.015,  # 1.5%的涨跌阈值
            model_name="btc_lstm_example"
        )
        
        print(f"LSTM模型训练完成!")
        print(f"训练准确率: {results['accuracy']:.4f}")
        
    except Exception as e:
        print(f"LSTM模型训练失败: {e}")
        return
    
    # 3. 进行预测
    print("\n3. 进行预测...")
    try:
        predictions, probabilities = lstm_model.predict(df)
        
        # 显示最近几个预测
        print("最近5个预测结果:")
        labels = ['下跌', '横盘', '上涨']
        for i in range(-5, 0):
            pred = predictions[i]
            prob = probabilities[i]
            print(f"  {i}: {labels[pred]} (概率: {prob[pred]:.3f})")
        
    except Exception as e:
        print(f"预测失败: {e}")
        return
    
    # 4. 回测
    print("\n4. 进行回测...")
    backtest_engine = BacktestEngine()
    
    try:
        backtest_results = backtest_engine.run_backtest(
            df, 
            predictions,
            strategy_name="LSTM_Example"
        )
        
        print("回测完成!")
        
    except Exception as e:
        print(f"回测失败: {e}")
        return
    
    # 5. 模型比较（可选）
    print("\n5. 是否进行模型比较? (y/n): ", end="")
    choice = input().lower()
    
    if choice == 'y':
        print("开始模型比较...")
        comparison = ModelComparison()
        
        try:
            comparison_results = comparison.compare_models(
                df,
                test_traditional=True,
                test_lstm=True,
                lstm_sequence_length=60,
                epochs=20  # 比较时使用较少轮数以节省时间
            )
            
            comparison.print_comparison_summary()
            comparison.plot_comparison(df)
            
        except Exception as e:
            print(f"模型比较失败: {e}")
    
    print("\n=== 示例完成 ===")


if __name__ == "__main__":
    main()