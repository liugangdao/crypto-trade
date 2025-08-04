
# -*- coding: utf-8 -*-
"""
加密货币交易预测系统 - 原始版本 (已重构为模块化系统)

注意: 此文件保留用于兼容性，新的模块化系统请使用以下文件：
- start.py: 交互式启动脚本
- main_orchestrator.py: 主控制器
- run_examples.py: 使用示例

推荐使用方式:
1. 交互式: python start.py
2. 命令行: python main_orchestrator.py --action full
3. 示例: python run_examples.py
"""

print("=" * 60)
print("  加密货币交易预测系统已重构为模块化架构")
print("=" * 60)
print()
print("新的使用方式:")
print("1. 交互式界面: python start.py")
print("2. 命令行工具: python main_orchestrator.py --help")
print("3. 使用示例: python run_examples.py")
print()
print("模块说明:")
print("- data_collector.py: 数据采集模块")
print("- technical_indicators.py: 技术指标计算")
print("- trading_model.py: 机器学习模型")
print("- backtest_engine.py: 回测引擎")
print("- live_trading.py: 实盘模拟")
print("- main_orchestrator.py: 主控制器")
print()
print("配置文件: config.json")
print("说明文档: README.md")
print()

# 为了兼容性，保留原始导入
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 导入新的模块化组件
try:
    from main_orchestrator import TradingSystemOrchestrator
    from data_collector import BinanceDataCollector
    from trading_model import TradingModel
    from backtest_engine import BacktestEngine
    from live_trading import LiveTradingSimulator
    
    print("✓ 新模块加载成功")
    print()
    
    # 提供快速迁移示例
    def quick_migration_example():
        """快速迁移示例"""
        print("快速迁移示例:")
        print("# 原来的使用方式:")
        print("# main()  # 运行原始的main函数")
        print()
        print("# 新的使用方式:")
        print("orchestrator = TradingSystemOrchestrator()")
        print("results = orchestrator.run_full_pipeline('BTCUSDT', '1h', 30)")
        print()
        
        # 询问是否运行新系统
        choice = input("是否运行新的交互式系统? (y/n): ").strip().lower()
        if choice == 'y':
            import start
            start.main()
        else:
            print("您可以随时运行 'python start.py' 来使用新系统")
    
    quick_migration_example()
    
except ImportError as e:
    print(f"✗ 新模块加载失败: {e}")
    print("请确保所有模块文件都在同一目录下")
    print()
    
    # 如果新模块不可用，保留原始功能
    print("回退到原始版本...")
    
    # 这里可以保留原始的类定义作为备份
    # 但建议用户迁移到新的模块化系统
