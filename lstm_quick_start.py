#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM模型快速开始示例
演示如何快速使用LSTM模型进行交易预测
"""

from main_orchestrator import TradingSystemOrchestrator


def main():
    print("=== LSTM模型快速开始 ===")
    print("这个示例将演示如何使用LSTM模型进行交易预测")
    print()
    
    # 初始化系统
    orchestrator = TradingSystemOrchestrator()
    
    # 切换到LSTM模型
    print("1. 切换到LSTM模型...")
    orchestrator.switch_model_type("lstm")
    
    # 数据采集
    print("\n2. 采集数据...")
    success = orchestrator.step1_collect_data(
        symbols=["BTCUSDT"], 
        intervals=["5m"], 
        days_back=180  # LSTM需要更多数据
    )
    
    if not success:
        print("数据采集失败，请检查网络连接")
        return
    
    # 训练LSTM模型
    print("\n3. 训练LSTM模型...")
    print("注意: LSTM训练可能需要几分钟时间...")
    
    # 调整LSTM参数以加快演示速度
    orchestrator.config["model"]["lstm"]["epochs"] = 50  # 减少训练轮数
    
    model_results = orchestrator.step2_train_model("BTCUSDT", "5m", "lstm_demo")
    
    if not model_results:
        print("LSTM模型训练失败")
        return
    
    print(f"✓ LSTM模型训练完成，准确率: {model_results['accuracy']:.4f}")
    
    # 回测
    print("\n4. 运行回测...")
    backtest_results = orchestrator.step3_backtest("latest", "BTCUSDT", "5m", "LSTM_Demo")
    
    if backtest_results:
        print(f"✓ 回测完成")
        print(f"  总收益率: {backtest_results['total_return']:.2%}")
        print(f"  基准收益率: {backtest_results['buy_hold_return']:.2%}")
        print(f"  超额收益: {backtest_results['excess_return']:.2%}")
        print(f"  夏普比率: {backtest_results['sharpe_ratio']:.3f}")
        print(f"  最大回撤: {backtest_results['max_drawdown']:.2%}")
    
    # 快速预测
    print("\n5. 获取当前预测...")
    prediction = orchestrator.quick_prediction("BTCUSDT", "5m", "latest")
    
    if prediction:
        print(f"✓ 当前预测: {prediction['prediction_label']}")
    
    print("\n=== LSTM演示完成 ===")
    print("您可以:")
    print("1. 运行 python start.py 使用交互式界面")
    print("2. 运行 python main_orchestrator.py --action compare 比较模型性能")
    print("3. 查看生成的图表和结果文件")


if __name__ == "__main__":
    main()