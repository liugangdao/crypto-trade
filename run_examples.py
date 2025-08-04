# -*- coding: utf-8 -*-
"""
使用示例脚本
演示如何使用各个模块
"""

from main_orchestrator import TradingSystemOrchestrator
from data_collector import BinanceDataCollector
from trading_model import TradingModel, quick_prediction
from backtest_engine import BacktestEngine
from live_trading import quick_live_prediction


def example_1_quick_start():
    """示例1: 快速开始 - 运行完整流程"""
    print("=== 示例1: 快速开始 ===")
    
    # 初始化系统
    orchestrator = TradingSystemOrchestrator()
    
    # 运行完整流程
    results = orchestrator.run_full_pipeline(
        symbol="BTCUSDT",
        interval="1h", 
        days_back=30  # 使用较少数据进行快速演示
    )
    
    if results:
        print("完整流程执行成功！")
        return results
    else:
        print("流程执行失败")
        return None


def example_2_step_by_step():
    """示例2: 分步执行"""
    print("\n=== 示例2: 分步执行 ===")
    
    orchestrator = TradingSystemOrchestrator()
    
    # 步骤1: 数据采集
    print("\n步骤1: 数据采集")
    success = orchestrator.step1_collect_data(
        symbols=["BTCUSDT"],
        intervals=["1h"],
        days_back=30
    )
    
    if not success:
        print("数据采集失败")
        return None
    
    # 步骤2: 模型训练
    print("\n步骤2: 模型训练")
    model_results = orchestrator.step2_train_model("BTCUSDT", "1h")
    
    if not model_results:
        print("模型训练失败")
        return None
    
    # 步骤3: 策略回测
    print("\n步骤3: 策略回测")
    backtest_results = orchestrator.step3_backtest("latest", "BTCUSDT", "1h")
    
    if not backtest_results:
        print("回测失败")
        return None
    
    # 步骤4: 快速预测
    print("\n步骤4: 快速预测")
    prediction = orchestrator.quick_prediction("BTCUSDT", "1h")
    
    return {
        'model_results': model_results,
        'backtest_results': backtest_results,
        'prediction': prediction
    }


def example_3_independent_modules():
    """示例3: 独立使用各个模块"""
    print("\n=== 示例3: 独立使用模块 ===")
    
    # 1. 独立使用数据采集器
    print("\n1. 数据采集器")
    collector = BinanceDataCollector()
    
    # 测试连接
    if collector.test_connection():
        # 获取数据
        df = collector.get_klines("BTCUSDT", "1h", limit=100)
        if df is not None:
            print(f"获取数据成功: {len(df)} 条")
            
            # 保存数据
            collector.save_data(df, "BTCUSDT", "1h")
        else:
            print("获取数据失败")
    
    # 2. 独立使用模型
    print("\n2. 交易模型")
    
    # 尝试加载本地数据
    df = collector.load_data("BTCUSDT", "1h")
    if df is not None and len(df) > 100:
        model = TradingModel()
        
        # 训练模型
        try:
            results = model.train_model(df.tail(500))  # 使用最近500条数据
            print(f"模型训练成功，准确率: {results['accuracy']:.4f}")
            
            # 进行预测
            predictions, probabilities = model.predict(df.tail(10))
            print(f"最新预测: {['下跌', '横盘', '上涨'][predictions[-1]]}")
            
        except Exception as e:
            print(f"模型训练失败: {e}")
    
    # 3. 独立使用回测引擎
    print("\n3. 回测引擎")
    if df is not None and model.is_trained:
        backtest = BacktestEngine(initial_capital=1000)
        
        # 生成简单的预测信号用于演示
        predictions = [1] * len(df)  # 全部横盘信号
        
        results = backtest.run_backtest(df.tail(100), predictions[-100:])
        print(f"回测完成，收益率: {results['total_return']:.2%}")


def example_4_quick_prediction():
    """示例4: 快速预测"""
    print("\n=== 示例4: 快速预测 ===")
    
    # 方式1: 使用主控制器
    orchestrator = TradingSystemOrchestrator()
    result1 = orchestrator.quick_prediction("BTCUSDT", "1h")
    
    # 方式2: 使用独立函数
    result2 = quick_live_prediction("BTCUSDT", "1h")
    
    if result1 or result2:
        print("快速预测成功")
    else:
        print("快速预测失败，请确保有可用的模型")


def example_5_batch_operations():
    """示例5: 批量操作"""
    print("\n=== 示例5: 批量操作 ===")
    
    orchestrator = TradingSystemOrchestrator()
    
    # 批量数据采集
    print("\n批量数据采集")
    success = orchestrator.step1_collect_data(
        symbols=["BTCUSDT", "ETHUSDT"],
        intervals=["1h"],
        days_back=7  # 使用较少数据
    )
    
    if success:
        # 为多个交易对训练模型
        symbols = ["BTCUSDT", "ETHUSDT"]
        
        for symbol in symbols:
            print(f"\n训练 {symbol} 模型")
            try:
                results = orchestrator.step2_train_model(symbol, "1h")
                if results:
                    print(f"{symbol} 模型训练成功")
                    
                    # 运行回测
                    backtest_results = orchestrator.step3_backtest("latest", symbol, "1h")
                    if backtest_results:
                        print(f"{symbol} 回测完成，收益率: {backtest_results['total_return']:.2%}")
                
            except Exception as e:
                print(f"{symbol} 处理失败: {e}")


def example_6_system_management():
    """示例6: 系统管理"""
    print("\n=== 示例6: 系统管理 ===")
    
    orchestrator = TradingSystemOrchestrator()
    
    # 显示系统状态
    orchestrator.show_status()
    
    # 清理旧数据
    print("\n清理旧数据")
    if orchestrator.data_collector:
        orchestrator.data_collector.clean_old_data(days_to_keep=30)
    
    # 模型管理
    print("\n模型管理")
    if orchestrator.model:
        models_info = orchestrator.model.list_models()
        
        # 如果有多个模型，可以删除旧的
        if len(models_info) > 3:
            oldest_model = min(models_info, key=lambda x: x['modified_time'])
            print(f"删除最旧的模型: {oldest_model['name']}")
            # orchestrator.model.delete_model(oldest_model['name'])


def main():
    """主函数 - 运行所有示例"""
    print("加密货币交易预测系统 - 使用示例")
    print("=" * 50)
    
    examples = [
        ("快速开始", example_1_quick_start),
        ("分步执行", example_2_step_by_step),
        ("独立模块", example_3_independent_modules),
        ("快速预测", example_4_quick_prediction),
        ("批量操作", example_5_batch_operations),
        ("系统管理", example_6_system_management)
    ]
    
    print("可用示例:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"{i}. {name}")
    
    print("\n选择要运行的示例 (1-6), 或按回车运行示例1:")
    choice = input().strip()
    
    if not choice:
        choice = "1"
    
    try:
        choice_idx = int(choice) - 1
        if 0 <= choice_idx < len(examples):
            name, func = examples[choice_idx]
            print(f"\n运行示例: {name}")
            print("=" * 30)
            
            try:
                result = func()
                print(f"\n示例 '{name}' 执行完成")
                return result
            except Exception as e:
                print(f"示例执行出错: {e}")
                return None
        else:
            print("无效选择")
            return None
            
    except ValueError:
        print("请输入有效数字")
        return None


if __name__ == "__main__":
    main()