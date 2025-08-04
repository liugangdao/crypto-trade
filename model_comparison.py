# -*- coding: utf-8 -*-
"""
模型比较工具
比较传统机器学习模型和LSTM模型的性能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from trading_model import TradingModel
from lstm_trading_model import LSTMTradingModel
from backtest_engine import BacktestEngine
from data_collector import BinanceDataCollector


class ModelComparison:
    """模型比较工具"""
    
    def __init__(self):
        self.results = {}
        self.backtest_engine = BacktestEngine()
    
    def compare_models(self, df, test_traditional=True, test_lstm=True, 
                      lstm_sequence_length=60, epochs=50):
        """
        比较不同模型的性能
        
        参数:
        df: 价格数据
        test_traditional: 是否测试传统机器学习模型
        test_lstm: 是否测试LSTM模型
        lstm_sequence_length: LSTM序列长度
        epochs: LSTM训练轮数
        """
        print("=== 开始模型比较 ===")
        
        if len(df) < 1000:
            print("警告: 数据量较少，可能影响模型性能比较")
        
        # 1. 传统机器学习模型
        if test_traditional:
            print("\n1. 训练传统机器学习模型...")
            try:
                traditional_model = TradingModel()
                traditional_results = traditional_model.train_model(
                    df, 
                    model_name=f"comparison_traditional_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                
                # 进行预测
                predictions_traditional, probs_traditional = traditional_model.predict(df)
                
                # 回测
                backtest_traditional = self.backtest_engine.run_backtest(
                    df, 
                    predictions_traditional,
                    strategy_name=f"Traditional_ML_{datetime.now().strftime('%H%M%S')}"
                )
                
                self.results['traditional'] = {
                    'model_results': traditional_results,
                    'predictions': predictions_traditional,
                    'probabilities': probs_traditional,
                    'backtest_results': backtest_traditional,
                    'model_type': 'Traditional ML'
                }
                
                print(f"传统模型训练完成 - 准确率: {traditional_results['accuracy']:.4f}")
                print(f"回测收益率: {backtest_traditional['total_return']:.2%}")
                
            except Exception as e:
                print(f"传统模型训练失败: {e}")
                self.results['traditional'] = None
        
        # 2. LSTM模型
        if test_lstm:
            print("\n2. 训练LSTM模型...")
            try:
                lstm_model = LSTMTradingModel(sequence_length=lstm_sequence_length)
                lstm_results = lstm_model.train_model(
                    df, 
                    epochs=epochs,
                    model_name=f"comparison_lstm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                
                # 进行预测
                predictions_lstm, probs_lstm = lstm_model.predict(df)
                
                # 回测
                backtest_lstm = self.backtest_engine.run_backtest(
                    df, 
                    predictions_lstm,
                    strategy_name=f"LSTM_{datetime.now().strftime('%H%M%S')}"
                )
                
                self.results['lstm'] = {
                    'model_results': lstm_results,
                    'predictions': predictions_lstm,
                    'probabilities': probs_lstm,
                    'backtest_results': backtest_lstm,
                    'model_type': 'LSTM'
                }
                
                print(f"LSTM模型训练完成 - 准确率: {lstm_results['accuracy']:.4f}")
                print(f"回测收益率: {backtest_lstm['total_return']:.2%}")
                
            except Exception as e:
                print(f"LSTM模型训练失败: {e}")
                self.results['lstm'] = None
        
        # 3. 基准策略（买入持有）
        print("\n3. 计算基准策略...")
        buy_hold_return = (df['close'].iloc[-1] / df['close'].iloc[0]) - 1
        self.results['benchmark'] = {
            'total_return': buy_hold_return,
            'model_type': 'Buy & Hold'
        }
        print(f"买入持有收益率: {buy_hold_return:.2%}")
        
        return self.results
    
    def print_comparison_summary(self):
        """打印比较摘要"""
        if not self.results:
            print("没有比较结果")
            return
        
        print("\n" + "="*60)
        print("模型性能比较摘要")
        print("="*60)
        
        # 创建比较表格
        comparison_data = []
        
        for model_name, result in self.results.items():
            if result is None:
                continue
                
            if model_name == 'benchmark':
                comparison_data.append({
                    '模型类型': result['model_type'],
                    '预测准确率': 'N/A',
                    '总收益率': f"{result['total_return']:.2%}",
                    '超额收益': 'N/A',
                    '夏普比率': 'N/A',
                    '最大回撤': 'N/A',
                    '交易次数': 'N/A',
                    '胜率': 'N/A'
                })
            else:
                backtest = result['backtest_results']
                model_acc = result['model_results']['accuracy']
                
                comparison_data.append({
                    '模型类型': result['model_type'],
                    '预测准确率': f"{model_acc:.2%}",
                    '总收益率': f"{backtest['total_return']:.2%}",
                    '超额收益': f"{backtest['excess_return']:.2%}",
                    '夏普比率': f"{backtest['sharpe_ratio']:.3f}",
                    '最大回撤': f"{backtest['max_drawdown']:.2%}",
                    '交易次数': backtest['num_trades'],
                    '胜率': f"{backtest['win_rate']:.2%}"
                })
        
        # 显示比较表格
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        # 找出最佳模型
        print("\n" + "-"*40)
        print("最佳模型分析:")
        
        best_return = -float('inf')
        best_sharpe = -float('inf')
        best_accuracy = 0
        
        best_return_model = None
        best_sharpe_model = None
        best_accuracy_model = None
        
        for model_name, result in self.results.items():
            if result is None or model_name == 'benchmark':
                continue
                
            backtest = result['backtest_results']
            model_acc = result['model_results']['accuracy']
            
            if backtest['total_return'] > best_return:
                best_return = backtest['total_return']
                best_return_model = result['model_type']
            
            if backtest['sharpe_ratio'] > best_sharpe:
                best_sharpe = backtest['sharpe_ratio']
                best_sharpe_model = result['model_type']
            
            if model_acc > best_accuracy:
                best_accuracy = model_acc
                best_accuracy_model = result['model_type']
        
        print(f"最高收益率: {best_return_model} ({best_return:.2%})")
        print(f"最高夏普比率: {best_sharpe_model} ({best_sharpe:.3f})")
        print(f"最高预测准确率: {best_accuracy_model} ({best_accuracy:.2%})")
    
    def plot_comparison(self, df, save_plot=True):
        """绘制比较图表"""
        if not self.results:
            print("没有比较结果可绘制")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. 收益率比较
        ax1 = axes[0, 0]
        returns_data = []
        model_names = []
        
        for model_name, result in self.results.items():
            if result is None:
                continue
                
            if model_name == 'benchmark':
                returns_data.append(result['total_return'])
                model_names.append(result['model_type'])
            else:
                returns_data.append(result['backtest_results']['total_return'])
                model_names.append(result['model_type'])
        
        bars = ax1.bar(model_names, [r*100 for r in returns_data])
        ax1.set_title('总收益率比较 (%)')
        ax1.set_ylabel('收益率 (%)')
        
        # 为柱状图添加数值标签
        for bar, value in zip(bars, returns_data):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.1%}', ha='center', va='bottom')
        
        # 2. 夏普比率比较
        ax2 = axes[0, 1]
        sharpe_data = []
        sharpe_names = []
        
        for model_name, result in self.results.items():
            if result is None or model_name == 'benchmark':
                continue
            sharpe_data.append(result['backtest_results']['sharpe_ratio'])
            sharpe_names.append(result['model_type'])
        
        if sharpe_data:
            bars2 = ax2.bar(sharpe_names, sharpe_data)
            ax2.set_title('夏普比率比较')
            ax2.set_ylabel('夏普比率')
            
            for bar, value in zip(bars2, sharpe_data):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # 3. 预测准确率比较
        ax3 = axes[1, 0]
        accuracy_data = []
        accuracy_names = []
        
        for model_name, result in self.results.items():
            if result is None or model_name == 'benchmark':
                continue
            accuracy_data.append(result['model_results']['accuracy'])
            accuracy_names.append(result['model_type'])
        
        if accuracy_data:
            bars3 = ax3.bar(accuracy_names, [a*100 for a in accuracy_data])
            ax3.set_title('预测准确率比较 (%)')
            ax3.set_ylabel('准确率 (%)')
            
            for bar, value in zip(bars3, accuracy_data):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.1%}', ha='center', va='bottom')
        
        # 4. 组合价值走势比较
        ax4 = axes[1, 1]
        
        # 基准线（买入持有）
        buy_hold_values = (df['close'] / df['close'].iloc[0]) * 10000
        ax4.plot(df.index, buy_hold_values, label='买入持有', alpha=0.7, linewidth=2)
        
        # 各模型的组合价值
        for model_name, result in self.results.items():
            if result is None or model_name == 'benchmark':
                continue
                
            portfolio_values = result['backtest_results']['portfolio_values']
            if len(portfolio_values) == len(df) - 1:
                portfolio_index = df.index[1:]
            else:
                portfolio_index = df.index[:len(portfolio_values)]
            
            ax4.plot(portfolio_index, portfolio_values, 
                    label=result['model_type'], linewidth=2)
        
        ax4.set_title('组合价值走势比较')
        ax4.set_ylabel('组合价值 ($)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"比较图表已保存: {plot_path}")
        
        plt.show()
    
    def save_comparison_results(self, filename=None):
        """保存比较结果"""
        if not self.results:
            print("没有比较结果可保存")
            return
        
        if filename is None:
            filename = f"model_comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # 准备可序列化的数据
        save_data = {}
        
        for model_name, result in self.results.items():
            if result is None:
                continue
                
            if model_name == 'benchmark':
                save_data[model_name] = result
            else:
                # 只保存关键指标，避免序列化问题
                save_data[model_name] = {
                    'model_type': result['model_type'],
                    'accuracy': result['model_results']['accuracy'],
                    'total_return': result['backtest_results']['total_return'],
                    'excess_return': result['backtest_results']['excess_return'],
                    'sharpe_ratio': result['backtest_results']['sharpe_ratio'],
                    'max_drawdown': result['backtest_results']['max_drawdown'],
                    'win_rate': result['backtest_results']['win_rate'],
                    'num_trades': result['backtest_results']['num_trades']
                }
        
        import json
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        print(f"比较结果已保存: {filename}")
        return filename


def quick_model_comparison(symbol="BTCUSDT", interval="1h", limit=2000):
    """快速模型比较"""
    print(f"=== 快速模型比较: {symbol} {interval} ===")
    
    # 获取数据
    collector = BinanceDataCollector()
    df = collector.get_klines(symbol=symbol, interval=interval, limit=limit)
    
    if df is None:
        print("获取数据失败")
        return None
    
    print(f"数据获取成功: {len(df)} 行")
    
    # 进行模型比较
    comparison = ModelComparison()
    results = comparison.compare_models(
        df, 
        test_traditional=True, 
        test_lstm=True,
        lstm_sequence_length=60,
        epochs=30  # 快速测试用较少轮数
    )
    
    # 显示结果
    comparison.print_comparison_summary()
    
    # 绘制图表
    comparison.plot_comparison(df)
    
    # 保存结果
    comparison.save_comparison_results()
    
    return results


if __name__ == "__main__":
    # 运行快速比较
    results = quick_model_comparison()