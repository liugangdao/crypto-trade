# -*- coding: utf-8 -*-
"""
主控制器模块
提供统一的接口来管理整个交易系统
"""

import os
import json
import argparse
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from data_collector import BinanceDataCollector, batch_download_data
from technical_indicators import TechnicalIndicators
from trading_model import TradingModel, quick_prediction
from lstm_trading_model import LSTMTradingModel
from backtest_engine import BacktestEngine
from live_trading import LiveTradingSimulator, quick_live_prediction


class TradingSystemOrchestrator:
    """交易系统主控制器"""
    
    def __init__(self, config_file="config.json"):
        self.config_file = config_file
        self.config = self.load_config()
        
        # 初始化组件
        self.data_collector = None
        self.model = None
        self.lstm_model = None
        self.backtest_engine = None
        self.live_simulator = None
        
        print("=== 加密货币交易预测系统 ===")
        print(f"配置文件: {config_file}")
    
    def load_config(self):
        """加载配置文件"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                print(f"配置文件加载成功: {self.config_file}")
                return config
            except Exception as e:
                print(f"配置文件加载失败: {e}")
        
        # 使用默认配置
        default_config = self.get_default_config()
        self.save_config(default_config)
        return default_config
    
    def get_default_config(self):
        """获取默认配置"""
        return {
            "data": {
                "symbols": ["BTCUSDT", "ETHUSDT"],
                "intervals": ["1h"],
                "days_back": 90,
                "data_dir": "data"
            },
            "proxy": {
                "enabled": False,
                "http": "http://127.0.0.1:20171",
                "https": "http://127.0.0.1:20171"
            },
            "model": {
                "type": "traditional",
                "threshold": 0.0015,
                "test_size": 0.2,
                "model_dir": "models",
                "lstm": {
                    "sequence_length": 60,
                    "epochs": 50,
                    "batch_size": 32,
                    "learning_rate": 0.001,
                    "model_dir": "lstm_models"
                }
            },
            "backtest": {
                "initial_capital": 10000,
                "transaction_cost": 0.001,
                "results_dir": "backtest_results"
            },
            "live_trading": {
                "initial_capital": 10000,
                "position_size": 0.95,
                "check_interval": 60,
                "results_dir": "live_results"
            }
        }
    
    def save_config(self, config=None):
        """保存配置文件"""
        if config is None:
            config = self.config
        
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
            print(f"配置文件已保存: {self.config_file}")
        except Exception as e:
            print(f"配置文件保存失败: {e}")
    
    def initialize_components(self):
        """初始化系统组件"""
        print("\n初始化系统组件...")
        
        # 配置代理
        proxy = None
        if self.config["proxy"]["enabled"]:
            proxy = {
                'http': self.config["proxy"]["http"],
                'https': self.config["proxy"]["https"]
            }
        
        # 初始化数据采集器
        self.data_collector = BinanceDataCollector(
            proxy=proxy,
            data_dir=self.config["data"]["data_dir"]
        )
        
        # 初始化模型
        model_type = self.config["model"].get("type", "traditional")
        
        if model_type == "lstm":
            self.lstm_model = LSTMTradingModel(
                model_dir=self.config["model"]["lstm"]["model_dir"],
                sequence_length=self.config["model"]["lstm"]["sequence_length"]
            )
            self.model = self.lstm_model  # 保持兼容性
            print(f"使用LSTM模型 (序列长度: {self.config['model']['lstm']['sequence_length']})")
        else:
            self.model = TradingModel(
                model_dir=self.config["model"]["model_dir"]
            )
            print("使用传统机器学习模型")
        
        # 初始化回测引擎
        self.backtest_engine = BacktestEngine(
            initial_capital=self.config["backtest"]["initial_capital"],
            results_dir=self.config["backtest"]["results_dir"]
        )
        
        # 初始化实盘模拟器
        self.live_simulator = LiveTradingSimulator(
            initial_capital=self.config["live_trading"]["initial_capital"],
            data_collector=self.data_collector,
            results_dir=self.config["live_trading"]["results_dir"]
        )
        
        print("组件初始化完成")
    
    def step1_collect_data(self, symbols=None, intervals=None, days_back=None, force_update=False):
        """步骤1: 数据采集"""
        print("\n=== 步骤1: 数据采集 ===")
        
        if not self.data_collector:
            self.initialize_components()
        
        symbols = symbols or self.config["data"]["symbols"]
        intervals = intervals or self.config["data"]["intervals"]
        days_back = days_back or self.config["data"]["days_back"]
        
        print(f"交易对: {symbols}")
        print(f"时间间隔: {intervals}")
        print(f"历史天数: {days_back}")
        
        # 测试连接
        if not self.data_collector.test_connection():
            print("API连接失败，尝试使用本地数据")
            return False
        
        # 批量下载数据
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days_back)
        
        success_count = 0
        total_count = len(symbols) * len(intervals)
        
        for symbol in symbols:
            for interval in intervals:
                try:
                    df = self.data_collector.get_or_update_data(
                        symbol=symbol,
                        interval=interval,
                        start_time=start_time,
                        end_time=end_time,
                        force_update=force_update
                    )
                    
                    if df is not None:
                        success_count += 1
                        print(f"✓ {symbol} {interval}: {len(df)} 条数据")
                    else:
                        print(f"✗ {symbol} {interval}: 获取失败")
                
                except Exception as e:
                    print(f"✗ {symbol} {interval}: 错误 - {e}")
        
        print(f"\n数据采集完成: {success_count}/{total_count} 成功")
        
        # 显示本地数据状态
        print("\n本地数据文件:")
        self.data_collector.list_local_data()
        
        return success_count > 0
    
    def step2_train_model(self, symbol="BTCUSDT", interval="1h", model_name=None):
        """步骤2: 模型训练"""
        model_type = self.config["model"].get("type", "traditional")
        print(f"\n=== 步骤2: 模型训练 ({model_type.upper()}) ===")
        print(f"训练数据: {symbol} {interval}")
        
        if not self.data_collector:
            self.initialize_components()
        
        # 加载数据
        df = self.data_collector.load_data(symbol, interval)
        if df is None:
            print(f"未找到 {symbol} {interval} 的数据，请先执行数据采集")
            return None
        
        print(f"数据量: {len(df)} 条")
        print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")
        
        # 检查LSTM数据量要求
        if model_type == "lstm":
            min_data_required = self.config["model"]["lstm"]["sequence_length"] + 100
            if len(df) < min_data_required:
                print(f"LSTM模型需要至少 {min_data_required} 条数据，当前只有 {len(df)} 条")
                print("建议增加历史数据天数或使用传统模型")
                return None
        
        # 训练模型
        try:
            if model_type == "lstm":
                # LSTM模型训练
                results = self.model.train_model(
                    df,
                    test_size=self.config["model"]["test_size"],
                    periods_ahead=self.config["model"]["periods_ahead"],
                    threshold=self.config["model"]["threshold"],
                    epochs=self.config["model"]["lstm"]["epochs"],
                    batch_size=self.config["model"]["lstm"]["batch_size"],
                    learning_rate=self.config["model"]["lstm"]["learning_rate"],
                    model_name=model_name
                )
                
                print(f"\nLSTM模型训练完成:")
                print(f"  序列长度: {self.config['model']['lstm']['sequence_length']}")
                print(f"  训练轮数: {len(results['history']['train_loss'])}")
                print(f"  准确率: {results['accuracy']:.4f}")
                print(f"  保存名称: {results['saved_model_name']}")
                
            else:
                # 传统模型训练
                results = self.model.train_model(
                    df,
                    test_size=self.config["model"]["test_size"],
                    periods_ahead=self.config["model"]["periods_ahead"],
                    threshold=self.config["model"]["threshold"],
                    model_name=model_name
                )
                
                print(f"\n传统模型训练完成:")
                print(f"  模型类型: {results['model_name']}")
                print(f"  准确率: {results['accuracy']:.4f}")
                print(f"  保存名称: {results['saved_model_name']}")
            
            return results
            
        except Exception as e:
            print(f"模型训练失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def step3_backtest(self, model_name="latest", symbol="BTCUSDT", interval="1h", strategy_name=None):
        """步骤3: 策略回测"""
        print(f"\n=== 步骤3: 策略回测 ===")
        
        if not self.backtest_engine:
            self.initialize_components()
        
        # 加载模型
        if model_name == "latest":
            models_info = self.model.list_models()
            if not models_info:
                print("没有可用的模型，请先训练模型")
                return None
            latest_model = max(models_info, key=lambda x: x['modified_time'])
            model_name = latest_model['name']
        
        print(f"使用模型: {model_name}")
        
        model_info = self.model.load_model(model_name)
        if not model_info:
            print("模型加载失败")
            return None
        
        # 加载数据
        df = self.data_collector.load_data(symbol, interval)
        if df is None:
            print(f"未找到 {symbol} {interval} 的数据")
            return None
        
        print(f"回测数据: {symbol} {interval}, {len(df)} 条")
        
        # 进行预测
        predictions, _ = self.model.predict(df)
        
        # 运行回测
        if not strategy_name:
            strategy_name = f"{symbol}_{interval}_{model_name.replace('.pkl', '')}"
        
        results = self.backtest_engine.run_backtest(
            df,
            predictions,
            transaction_cost=self.config["backtest"]["transaction_cost"],
            strategy_name=strategy_name
        )
        
        # 绘制结果
        self.backtest_engine.plot_results(df, results)
        
        return results
    
    def step4_live_trading(self, model_name="latest", symbol="BTCUSDT", interval="1h", duration_minutes=60):
        """步骤4: 实盘模拟"""
        print(f"\n=== 步骤4: 实盘模拟 ===")
        
        if not self.live_simulator:
            self.initialize_components()
        
        # 加载模型
        if not self.live_simulator.load_model(model_name):
            print("模型加载失败")
            return None
        
        print(f"使用模型: {self.live_simulator.model_name}")
        
        # 运行实盘模拟
        results = self.live_simulator.simulate_trading(
            symbol=symbol,
            interval=interval,
            duration_minutes=duration_minutes,
            check_interval=self.config["live_trading"]["check_interval"]
        )
        
        return results
    
    def quick_prediction(self, symbol="BTCUSDT", interval="1h", model_name="latest"):
        """快速预测"""
        print(f"\n=== 快速预测 {symbol} ===")
        
        if not self.live_simulator:
            self.initialize_components()
        
        if not self.live_simulator.load_model(model_name):
            return None
        
        result = self.live_simulator.get_current_prediction(symbol, interval)
        
        if result:
            print(f"时间: {result['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"价格: ${result['price']:.2f}")
            print(f"预测: {result['prediction_label']}")
            print("概率分布:")
            for label, prob in result['probabilities'].items():
                print(f"  {label}: {prob:.3f}")
        
        return result
    
    def compare_models(self, symbol="BTCUSDT", interval="1h", lstm_epochs=30):
        """比较传统模型和LSTM模型性能"""
        print(f"\n=== 模型性能比较 ===")
        print(f"比较数据: {symbol} {interval}")
        
        if not self.data_collector:
            self.initialize_components()
        
        # 加载数据
        df = self.data_collector.load_data(symbol, interval)
        if df is None:
            print(f"未找到 {symbol} {interval} 的数据")
            return None
        
        print(f"数据量: {len(df)} 条")
        
        # 检查数据量是否足够LSTM
        min_data_required = self.config["model"]["lstm"]["sequence_length"] + 100
        if len(df) < min_data_required:
            print(f"数据量不足以训练LSTM模型 (需要至少 {min_data_required} 条)")
            return None
        
        try:
            from model_comparison import ModelComparison
            
            comparison = ModelComparison()
            results = comparison.compare_models(
                df,
                test_traditional=True,
                test_lstm=True,
                lstm_sequence_length=self.config["model"]["lstm"]["sequence_length"],
                epochs=lstm_epochs
            )
            
            # 显示比较结果
            comparison.print_comparison_summary()
            
            # 绘制比较图表
            comparison.plot_comparison(df)
            
            # 保存比较结果
            comparison.save_comparison_results()
            
            return results
            
        except Exception as e:
            print(f"模型比较失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def switch_model_type(self, model_type):
        """切换模型类型"""
        if model_type not in ["traditional", "lstm"]:
            print("模型类型必须是 'traditional' 或 'lstm'")
            return False
        
        print(f"切换模型类型到: {model_type}")
        
        # 更新配置
        self.config["model"]["type"] = model_type
        self.save_config()
        
        # 重新初始化模型
        if model_type == "lstm":
            self.lstm_model = LSTMTradingModel(
                model_dir=self.config["model"]["lstm"]["model_dir"],
                sequence_length=self.config["model"]["lstm"]["sequence_length"]
            )
            self.model = self.lstm_model
            print(f"已切换到LSTM模型 (序列长度: {self.config['model']['lstm']['sequence_length']})")
        else:
            self.model = TradingModel(
                model_dir=self.config["model"]["model_dir"]
            )
            print("已切换到传统机器学习模型")
        
        return True
    
    def show_status(self):
        """显示系统状态"""
        print("\n=== 系统状态 ===")
        
        # 数据状态
        if not self.data_collector:
            self.initialize_components()
        
        print("\n1. 数据状态:")
        self.data_collector.list_local_data()
        
        # 模型状态
        print("\n2. 模型状态:")
        model_type = self.config["model"].get("type", "traditional")
        if model_type == "lstm":
            print("LSTM模型:")
            self.model.list_models()
            # 也显示传统模型（如果存在）
            traditional_model = TradingModel(model_dir=self.config["model"]["model_dir"])
            print("\n传统模型:")
            traditional_model.list_models()
        else:
            print("传统模型:")
            self.model.list_models()
            # 也显示LSTM模型（如果存在）
            try:
                lstm_model = LSTMTradingModel(model_dir=self.config["model"]["lstm"]["model_dir"])
                print("\nLSTM模型:")
                lstm_model.list_models()
            except:
                pass
        
        # 回测结果状态
        print("\n3. 回测结果:")
        self.backtest_engine.list_results()
        
        # 实盘模拟状态
        print("\n4. 实盘模拟记录:")
        self.live_simulator.list_sessions()
    
    def run_full_pipeline(self, symbol="BTCUSDT", interval="1h", days_back=90):
        """运行完整流程"""
        print(f"\n=== 运行完整流程 ===")
        print(f"交易对: {symbol}")
        print(f"时间间隔: {interval}")
        print(f"历史天数: {days_back}")
        
        # 步骤1: 数据采集
        if not self.step1_collect_data([symbol], [interval], days_back):
            print("数据采集失败，流程终止")
            return None
        
        # 步骤2: 模型训练
        model_results = self.step2_train_model(symbol, interval)
        if not model_results:
            print("模型训练失败，流程终止")
            return None
        
        # 步骤3: 策略回测
        backtest_results = self.step3_backtest("latest", symbol, interval)
        if not backtest_results:
            print("回测失败，流程终止")
            return None
        
        # 步骤4: 快速预测演示
        prediction_result = self.quick_prediction(symbol, interval)
        
        print(f"\n=== 完整流程执行完成 ===")
        print(f"模型准确率: {model_results['accuracy']:.4f}")
        print(f"回测收益率: {backtest_results['total_return']:.2%}")
        print(f"当前预测: {prediction_result['prediction_label'] if prediction_result else 'N/A'}")
        
        return {
            'model_results': model_results,
            'backtest_results': backtest_results,
            'prediction_result': prediction_result
        }


def main():
    """主函数 - 命令行接口"""
    parser = argparse.ArgumentParser(description='加密货币交易预测系统')
    parser.add_argument('--config', default='config.json', help='配置文件路径')
    parser.add_argument('--action', choices=[
        'collect', 'train', 'backtest', 'live', 'predict', 'status', 'full', 'compare', 'switch'
    ], default='status', help='执行的操作')
    parser.add_argument('--symbol', default='BTCUSDT', help='交易对')
    parser.add_argument('--interval', default='1h', help='时间间隔')
    parser.add_argument('--model', default='latest', help='模型名称')
    parser.add_argument('--days', type=int, default=90, help='历史数据天数')
    parser.add_argument('--duration', type=int, default=60, help='实盘模拟持续时间(分钟)')
    parser.add_argument('--model-type', choices=['traditional', 'lstm'], help='模型类型')
    parser.add_argument('--epochs', type=int, default=30, help='LSTM训练轮数(用于比较)')
    
    args = parser.parse_args()
    
    # 初始化系统
    orchestrator = TradingSystemOrchestrator(args.config)
    
    # 执行相应操作
    if args.action == 'collect':
        orchestrator.step1_collect_data(days_back=args.days)
    
    elif args.action == 'train':
        orchestrator.step2_train_model(args.symbol, args.interval)
    
    elif args.action == 'backtest':
        orchestrator.step3_backtest(args.model, args.symbol, args.interval)
    
    elif args.action == 'live':
        orchestrator.step4_live_trading(args.model, args.symbol, args.interval, args.duration)
    
    elif args.action == 'predict':
        orchestrator.quick_prediction(args.symbol, args.interval, args.model)
    
    elif args.action == 'status':
        orchestrator.show_status()
    
    elif args.action == 'full':
        orchestrator.run_full_pipeline(args.symbol, args.interval, args.days)
    
    elif args.action == 'compare':
        orchestrator.compare_models(args.symbol, args.interval, args.epochs)
    
    elif args.action == 'switch':
        if args.model_type:
            orchestrator.switch_model_type(args.model_type)
        else:
            print("请指定模型类型: --model-type traditional 或 --model-type lstm")


if __name__ == "__main__":
    main()