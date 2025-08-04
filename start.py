#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统启动脚本
提供简单的交互式界面来使用交易系统
"""

import os
import sys
from main_orchestrator import TradingSystemOrchestrator


def print_banner():
    """打印系统横幅"""
    print("=" * 60)
    print("           加密货币交易预测系统")
    print("         Cryptocurrency Trading System")
    print("=" * 60)
    print()


def print_menu():
    """打印主菜单"""
    print("请选择操作:")
    print("1. 快速开始 (运行完整流程)")
    print("2. 数据采集")
    print("3. 模型训练")
    print("4. 策略回测")
    print("5. 实盘模拟")
    print("6. 快速预测")
    print("7. 系统状态")
    print("8. 配置管理")
    print("9. 模型比较 (传统 vs LSTM)")
    print("10. 切换模型类型")
    print("11. 运行示例")
    print("0. 退出")
    print("-" * 40)


def get_user_input(prompt, default=None):
    """获取用户输入"""
    if default:
        user_input = input(f"{prompt} (默认: {default}): ").strip()
        return user_input if user_input else default
    else:
        return input(f"{prompt}: ").strip()


def quick_start(orchestrator):
    """快速开始"""
    print("\n=== 快速开始 ===")
    print("这将运行完整的交易系统流程：数据采集 → 模型训练 → 回测 → 预测")
    
    symbol = get_user_input("交易对", "BTCUSDT")
    interval = get_user_input("时间间隔", "1h")
    days = int(get_user_input("历史数据天数", "30"))
    
    print(f"\n开始处理 {symbol} {interval}，使用最近 {days} 天数据...")
    
    try:
        results = orchestrator.run_full_pipeline(symbol, interval, days)
        if results:
            print("\n✓ 快速开始流程执行成功！")
            print(f"模型准确率: {results['model_results']['accuracy']:.4f}")
            print(f"回测收益率: {results['backtest_results']['total_return']:.2%}")
            if results['prediction_result']:
                print(f"当前预测: {results['prediction_result']['prediction_label']}")
        else:
            print("\n✗ 流程执行失败")
    except Exception as e:
        print(f"\n✗ 执行出错: {e}")


def data_collection(orchestrator):
    """数据采集"""
    print("\n=== 数据采集 ===")
    
    symbols_input = get_user_input("交易对 (用逗号分隔)", "BTCUSDT,ETHUSDT")
    symbols = [s.strip().upper() for s in symbols_input.split(',')]
    
    intervals_input = get_user_input("时间间隔 (用逗号分隔)", "1h")
    intervals = [i.strip() for i in intervals_input.split(',')]
    
    days = int(get_user_input("历史数据天数", "90"))
    
    force_update = get_user_input("强制更新 (y/n)", "n").lower() == 'y'
    
    print(f"\n开始采集数据...")
    print(f"交易对: {symbols}")
    print(f"时间间隔: {intervals}")
    print(f"天数: {days}")
    
    success = orchestrator.step1_collect_data(symbols, intervals, days, force_update)
    
    if success:
        print("\n✓ 数据采集完成")
    else:
        print("\n✗ 数据采集失败")


def model_training(orchestrator):
    """模型训练"""
    print("\n=== 模型训练 ===")
    
    # 显示当前模型类型
    current_type = orchestrator.config["model"].get("type", "traditional")
    print(f"当前模型类型: {current_type.upper()}")
    
    symbol = get_user_input("交易对", "BTCUSDT")
    interval = get_user_input("时间间隔", "1h")
    model_name = get_user_input("模型名称 (可选)", "")
    
    # 如果是LSTM，询问是否调整参数
    if current_type == "lstm":
        print(f"\nLSTM参数:")
        print(f"  序列长度: {orchestrator.config['model']['lstm']['sequence_length']}")
        print(f"  训练轮数: {orchestrator.config['model']['lstm']['epochs']}")
        print(f"  批次大小: {orchestrator.config['model']['lstm']['batch_size']}")
        
        adjust = get_user_input("是否调整LSTM参数? (y/n)", "n").lower() == 'y'
        if adjust:
            epochs = int(get_user_input("训练轮数", str(orchestrator.config['model']['lstm']['epochs'])))
            orchestrator.config['model']['lstm']['epochs'] = epochs
    
    print(f"\n开始训练{current_type.upper()}模型...")
    
    try:
        results = orchestrator.step2_train_model(symbol, interval, model_name or None)
        if results:
            print(f"\n✓ 模型训练成功")
            if current_type == "lstm":
                print(f"训练轮数: {len(results['history']['train_loss'])}")
            else:
                print(f"模型类型: {results['model_name']}")
            print(f"准确率: {results['accuracy']:.4f}")
            print(f"保存为: {results['saved_model_name']}")
        else:
            print("\n✗ 模型训练失败")
    except Exception as e:
        print(f"\n✗ 训练出错: {e}")


def strategy_backtest(orchestrator):
    """策略回测"""
    print("\n=== 策略回测 ===")
    
    model_name = get_user_input("模型名称", "latest")
    symbol = get_user_input("交易对", "BTCUSDT")
    interval = get_user_input("时间间隔", "1h")
    
    print(f"\n开始回测...")
    
    try:
        results = orchestrator.step3_backtest(model_name, symbol, interval)
        if results:
            print(f"\n✓ 回测完成")
            print(f"总收益率: {results['total_return']:.2%}")
            print(f"基准收益率: {results['buy_hold_return']:.2%}")
            print(f"超额收益: {results['excess_return']:.2%}")
            print(f"夏普比率: {results['sharpe_ratio']:.3f}")
            print(f"最大回撤: {results['max_drawdown']:.2%}")
            print(f"交易次数: {results['num_trades']}")
        else:
            print("\n✗ 回测失败")
    except Exception as e:
        print(f"\n✗ 回测出错: {e}")


def model_comparison(orchestrator):
    """模型比较"""
    print("\n=== 模型性能比较 ===")
    print("这将同时训练传统机器学习模型和LSTM模型，并比较它们的性能")
    
    symbol = get_user_input("交易对", "BTCUSDT")
    interval = get_user_input("时间间隔", "1h")
    epochs = int(get_user_input("LSTM训练轮数", "30"))
    
    print(f"\n开始模型比较...")
    print("注意: 这可能需要较长时间，特别是LSTM模型训练")
    
    try:
        results = orchestrator.compare_models(symbol, interval, epochs)
        if results:
            print(f"\n✓ 模型比较完成")
            print("详细结果已保存，图表已生成")
        else:
            print("\n✗ 模型比较失败")
    except Exception as e:
        print(f"\n✗ 比较出错: {e}")


def switch_model_type(orchestrator):
    """切换模型类型"""
    print("\n=== 切换模型类型 ===")
    
    current_type = orchestrator.config["model"].get("type", "traditional")
    print(f"当前模型类型: {current_type.upper()}")
    
    print("\n可选模型类型:")
    print("1. traditional - 传统机器学习模型 (随机森林、梯度提升)")
    print("2. lstm - 深度学习LSTM模型")
    
    choice = get_user_input("选择模型类型 (1/2)", "1")
    
    if choice == "1":
        new_type = "traditional"
    elif choice == "2":
        new_type = "lstm"
    else:
        print("无效选择")
        return
    
    if new_type == current_type:
        print(f"已经是{new_type.upper()}模型")
        return
    
    print(f"\n切换到{new_type.upper()}模型...")
    
    try:
        success = orchestrator.switch_model_type(new_type)
        if success:
            print(f"✓ 成功切换到{new_type.upper()}模型")
            if new_type == "lstm":
                print(f"序列长度: {orchestrator.config['model']['lstm']['sequence_length']}")
                print("注意: LSTM模型需要更多数据和训练时间")
        else:
            print("✗ 切换失败")
    except Exception as e:
        print(f"✗ 切换出错: {e}")


def live_simulation(orchestrator):
    """实盘模拟"""
    print("\n=== 实盘模拟 ===")
    
    model_name = get_user_input("模型名称", "latest")
    symbol = get_user_input("交易对", "BTCUSDT")
    interval = get_user_input("时间间隔", "1h")
    duration = int(get_user_input("持续时间 (分钟)", "10"))
    
    print(f"\n开始实盘模拟...")
    print(f"持续时间: {duration} 分钟")
    print("按 Ctrl+C 可以提前结束")
    
    try:
        results = orchestrator.step4_live_trading(model_name, symbol, interval, duration)
        if results:
            print(f"\n✓ 实盘模拟完成")
            final_status = results['final_status']
            print(f"最终收益率: {final_status['total_return']:.2%}")
            print(f"交易次数: {final_status['total_trades']}")
        else:
            print("\n✗ 实盘模拟失败")
    except KeyboardInterrupt:
        print("\n用户中断模拟")
    except Exception as e:
        print(f"\n✗ 模拟出错: {e}")


def quick_prediction(orchestrator):
    """快速预测"""
    print("\n=== 快速预测 ===")
    
    symbol = get_user_input("交易对", "BTCUSDT")
    interval = get_user_input("时间间隔", "1h")
    model_name = get_user_input("模型名称", "latest")
    
    print(f"\n获取 {symbol} 预测...")
    
    try:
        result = orchestrator.quick_prediction(symbol, interval, model_name)
        if result:
            print(f"\n✓ 预测成功")
        else:
            print("\n✗ 预测失败")
    except Exception as e:
        print(f"\n✗ 预测出错: {e}")


def system_status(orchestrator):
    """系统状态"""
    print("\n=== 系统状态 ===")
    orchestrator.show_status()


def config_management(orchestrator):
    """配置管理"""
    print("\n=== 配置管理 ===")
    print("当前配置:")
    
    config = orchestrator.config
    print(f"数据目录: {config['data']['data_dir']}")
    print(f"模型目录: {config['model']['model_dir']}")
    print(f"代理启用: {config['proxy']['enabled']}")
    print(f"初始资金: ${config['backtest']['initial_capital']}")
    
    print("\n配置选项:")
    print("1. 启用/禁用代理")
    print("2. 修改初始资金")
    print("3. 重置为默认配置")
    print("4. 返回主菜单")
    
    choice = get_user_input("选择", "4")
    
    if choice == "1":
        enabled = get_user_input("启用代理 (y/n)", "n").lower() == 'y'
        orchestrator.config['proxy']['enabled'] = enabled
        if enabled:
            http_proxy = get_user_input("HTTP代理", orchestrator.config['proxy']['http'])
            orchestrator.config['proxy']['http'] = http_proxy
            orchestrator.config['proxy']['https'] = http_proxy
        orchestrator.save_config()
        print("代理配置已更新")
    
    elif choice == "2":
        capital = float(get_user_input("初始资金", str(orchestrator.config['backtest']['initial_capital'])))
        orchestrator.config['backtest']['initial_capital'] = capital
        orchestrator.config['live_trading']['initial_capital'] = capital
        orchestrator.save_config()
        print("初始资金已更新")
    
    elif choice == "3":
        confirm = get_user_input("确认重置配置 (y/n)", "n").lower() == 'y'
        if confirm:
            orchestrator.config = orchestrator.get_default_config()
            orchestrator.save_config()
            print("配置已重置为默认值")


def run_examples():
    """运行示例"""
    print("\n=== 运行示例 ===")
    print("启动示例脚本...")
    
    try:
        import run_examples
        run_examples.main()
    except Exception as e:
        print(f"运行示例失败: {e}")


def main():
    """主函数"""
    print_banner()
    
    # 初始化系统
    try:
        orchestrator = TradingSystemOrchestrator()
        print("✓ 系统初始化成功")
    except Exception as e:
        print(f"✗ 系统初始化失败: {e}")
        return
    
    # 主循环
    while True:
        print()
        print_menu()
        
        choice = input("请选择 (0-9): ").strip()
        
        if choice == "0":
            print("感谢使用！再见！")
            break
        
        elif choice == "1":
            quick_start(orchestrator)
        
        elif choice == "2":
            data_collection(orchestrator)
        
        elif choice == "3":
            model_training(orchestrator)
        
        elif choice == "4":
            strategy_backtest(orchestrator)
        
        elif choice == "5":
            live_simulation(orchestrator)
        
        elif choice == "6":
            quick_prediction(orchestrator)
        
        elif choice == "7":
            system_status(orchestrator)
        
        elif choice == "8":
            config_management(orchestrator)
        
        elif choice == "9":
            model_comparison(orchestrator)
        
        elif choice == "10":
            switch_model_type(orchestrator)
        
        elif choice == "11":
            run_examples()
        
        else:
            print("无效选择，请重新输入")
        
        # 等待用户按键继续
        if choice != "0":
            input("\n按回车键继续...")


if __name__ == "__main__":
    main()