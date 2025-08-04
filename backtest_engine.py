# -*- coding: utf-8 -*-
"""
Backtest Engine Module
Handles strategy backtesting and performance analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class BacktestEngine:
    """Backtest Engine for trading strategies"""
    
    def __init__(self, initial_capital=10000, results_dir="backtest_results"):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = 0
        self.trades = []
        self.portfolio_values = []
        self.results_dir = results_dir
        
        # Create results directory
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
            print(f"Created backtest results directory: {self.results_dir}")
    
    def run_backtest(self, df, predictions, transaction_cost=0.0001, strategy_name=None, max_position_size=0.95):
        """
        Run backtest
        
        Parameters:
        df: Price data
        predictions: Model prediction results
        transaction_cost: Transaction cost
        strategy_name: Strategy name
        max_position_size: Maximum percentage of capital to use per trade
        """
        print("Starting backtest...")
        
        self.capital = self.initial_capital
        self.positions = 0
        self.trades = []
        self.portfolio_values = []
        
        # 验证预测数据
        print(f"数据长度: {len(df)}, 预测长度: {len(predictions)}")
        if not self._validate_predictions(predictions):
            print("预测数据质量不佳，可能影响回测结果")
        
        for i in range(1, len(df)):
            current_price = df['close'].iloc[i]
            prediction = predictions[i-1] if i-1 < len(predictions) else 1
            
            # Trading logic
            if prediction == 2 and self.positions == 0:  # Buy signal
                available_capital = self.capital * max_position_size
                shares_to_buy = available_capital / (current_price * (1 + transaction_cost))
                cost = shares_to_buy * current_price * (1 + transaction_cost)
                
                if cost <= self.capital and shares_to_buy > 0:
                    self.positions = shares_to_buy
                    self.capital -= cost
                    self.trades.append({
                        'timestamp': df.index[i],
                        'action': 'BUY',
                        'price': current_price,
                        'shares': shares_to_buy,
                        'capital': self.capital,
                        'portfolio_value': self.capital + self.positions * current_price
                    })
                    print(f"执行买入: {shares_to_buy:.6f} @ ${current_price:.2f}")
            
            elif prediction == 0 and self.positions > 0:  # Sell signal
                proceeds = self.positions * current_price * (1 - transaction_cost)
                self.capital += proceeds
                self.trades.append({
                    'timestamp': df.index[i],
                    'action': 'SELL',
                    'price': current_price,
                    'shares': self.positions,
                    'capital': self.capital,
                    'portfolio_value': self.capital
                })
                print(f"执行卖出: {self.positions:.6f} @ ${current_price:.2f}")
                self.positions = 0
            
            # Calculate current portfolio value
            portfolio_value = self.capital + self.positions * current_price
            self.portfolio_values.append(portfolio_value)
        
        # Calculate final returns
        final_value = self.capital + self.positions * df['close'].iloc[-1]
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        # Calculate benchmark return (buy and hold)
        buy_hold_return = (df['close'].iloc[-1] / df['close'].iloc[0]) - 1
        
        # Calculate other metrics
        returns = pd.Series(self.portfolio_values).pct_change().dropna()
        trade_analysis = self._analyze_trades()
        
        results = {
            'initial_capital': self.initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'buy_hold_return': buy_hold_return,
            'excess_return': total_return - buy_hold_return,
            'trades': self.trades,
            'portfolio_values': self.portfolio_values,
            'num_trades': len(self.trades),
            'win_rate': self._calculate_win_rate(),
            'sharpe_ratio': self._calculate_sharpe_ratio(returns),
            'max_drawdown': self._calculate_max_drawdown(),
            'volatility': returns.std() * np.sqrt(252) if len(returns) > 1 else 0,
            'profit_factor': trade_analysis['profit_factor'],
            'avg_profit_per_trade': trade_analysis['avg_profit_per_trade'],
            'avg_loss_per_trade': trade_analysis['avg_loss_per_trade'],
            'largest_win': trade_analysis['largest_win'],
            'largest_loss': trade_analysis['largest_loss'],
            'strategy_name': strategy_name or f"Strategy_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'backtest_period': f"{df.index[0]} to {df.index[-1]}",
            'data_points': len(df)
        }
        
        print(f"Backtest completed:")
        print(f"  Initial capital: ${self.initial_capital:.2f}")
        print(f"  Final value: ${final_value:.2f}")
        print(f"  Total return: {total_return:.2%}")
        print(f"  Benchmark return: {buy_hold_return:.2%}")
        print(f"  Excess return: {results['excess_return']:.2%}")
        print(f"  Number of trades: {len(self.trades)}")
        print(f"  Win rate: {results['win_rate']:.2f}%")
        print(f"  Sharpe ratio: {results['sharpe_ratio']:.3f}")
        print(f"  Max drawdown: {results['max_drawdown']:.2%}")
        
        # Auto-save results
        self.save_results(results)
        
        return results
    
    def _validate_predictions(self, predictions):
        """验证预测数据质量"""
        if len(predictions) == 0:
            print("警告: 预测数据为空")
            return False
        
        unique_preds = np.unique(predictions)
        print(f"预测类别: {unique_preds}")
        
        # 检查是否只有一个类别
        if len(unique_preds) == 1:
            print(f"警告: 所有预测都是同一类别 ({unique_preds[0]})")
            if unique_preds[0] == 1:  # 全是横盘
                print("建议: 调整模型阈值或重新训练模型")
            return False
        
        # 检查预测分布
        pred_counts = np.bincount(predictions.astype(int))
        for i, count in enumerate(pred_counts):
            if count > 0:
                percentage = count / len(predictions) * 100
                label = ['下跌', '横盘', '上涨'][i]
                print(f"{label}: {count} ({percentage:.1f}%)")
        
        return True
    
    def _calculate_win_rate(self):
        """Calculate win rate"""
        if len(self.trades) < 2:
            return 0
        
        profitable_trades = 0
        total_complete_trades = 0
        i = 0
        
        while i < len(self.trades) - 1:
            if self.trades[i]['action'] == 'BUY' and i + 1 < len(self.trades) and self.trades[i+1]['action'] == 'SELL':
                buy_price = self.trades[i]['price']
                sell_price = self.trades[i+1]['price']
                total_complete_trades += 1
                if sell_price > buy_price:
                    profitable_trades += 1
                i += 2
            else:
                i += 1
        
        return (profitable_trades / total_complete_trades * 100) if total_complete_trades > 0 else 0
    
    def _analyze_trades(self):
        """Analyze individual trade performance"""
        if len(self.trades) < 2:
            return {
                'avg_profit_per_trade': 0,
                'avg_loss_per_trade': 0,
                'profit_factor': 0,
                'largest_win': 0,
                'largest_loss': 0
            }
        
        profits = []
        losses = []
        i = 0
        
        while i < len(self.trades) - 1:
            if self.trades[i]['action'] == 'BUY' and i + 1 < len(self.trades) and self.trades[i+1]['action'] == 'SELL':
                buy_price = self.trades[i]['price']
                sell_price = self.trades[i+1]['price']
                shares = self.trades[i]['shares']
                
                # Calculate P&L including transaction costs
                buy_cost = shares * buy_price * 1.001  # 0.1% transaction cost
                sell_proceeds = shares * sell_price * 0.999  # 0.1% transaction cost
                pnl = sell_proceeds - buy_cost
                
                if pnl > 0:
                    profits.append(pnl)
                else:
                    losses.append(abs(pnl))
                i += 2
            else:
                i += 1
        
        avg_profit = np.mean(profits) if profits else 0
        avg_loss = np.mean(losses) if losses else 0
        total_profit = sum(profits) if profits else 0
        total_loss = sum(losses) if losses else 0
        
        return {
            'avg_profit_per_trade': avg_profit,
            'avg_loss_per_trade': avg_loss,
            'profit_factor': total_profit / total_loss if total_loss > 0 else float('inf') if total_profit > 0 else 0,
            'largest_win': max(profits) if profits else 0,
            'largest_loss': max(losses) if losses else 0,
            'total_profit': total_profit,
            'total_loss': total_loss
        }
    
    def _calculate_sharpe_ratio(self, returns, risk_free_rate=0.02):
        """Calculate Sharpe ratio"""
        if len(returns) < 2:
            return 0
        
        # 过滤无效值
        returns = returns.dropna()
        if len(returns) < 2:
            return 0
        
        # 计算超额收益
        excess_returns = returns - risk_free_rate / 252
        
        # 检查标准差
        std_dev = excess_returns.std()
        if std_dev == 0 or pd.isna(std_dev):
            return 0
        
        # 计算夏普比率
        sharpe = excess_returns.mean() / std_dev * np.sqrt(252)
        
        # 检查结果是否合理
        if pd.isna(sharpe) or abs(sharpe) > 10:  # 夏普比率通常在-3到3之间
            return 0
        
        return sharpe
    
    def _calculate_max_drawdown(self):
        """Calculate maximum drawdown"""
        if len(self.portfolio_values) < 2:
            return 0
        
        portfolio_series = pd.Series(self.portfolio_values)
        peak = portfolio_series.expanding().max()
        drawdown = (portfolio_series - peak) / peak
        max_dd = drawdown.min()
        return abs(max_dd) * 100 if not pd.isna(max_dd) else 0
    
    def plot_results(self, df, results=None, save_plot=True):
        """绘制回测结果"""
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12))
        
        # 价格走势和交易点
        ax1.plot(df.index, df['close'], label='价格', alpha=0.7, linewidth=1)
        
        buy_trades = [t for t in self.trades if t['action'] == 'BUY']
        sell_trades = [t for t in self.trades if t['action'] == 'SELL']
        
        if buy_trades:
            buy_timestamps = [t['timestamp'] for t in buy_trades]
            buy_prices = [t['price'] for t in buy_trades]
            ax1.scatter(buy_timestamps, buy_prices, color='green', marker='^', 
                       s=100, label='BUY', zorder=5)
        
        if sell_trades:
            sell_timestamps = [t['timestamp'] for t in sell_trades]
            sell_prices = [t['price'] for t in sell_trades]
            ax1.scatter(sell_timestamps, sell_prices, color='red', marker='v', 
                       s=100, label='SELL', zorder=5)
        
        ax1.set_title('price and trade signal')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 组合价值对比
        if len(self.portfolio_values) == len(df) - 1:
            portfolio_series = pd.Series(self.portfolio_values, index=df.index[1:])
        else:
            portfolio_series = pd.Series(self.portfolio_values, index=df.index[:len(self.portfolio_values)])
        ax2.plot(portfolio_series.index, portfolio_series.values, label='策略收益', linewidth=2)
        
        # 基准收益（买入持有）
        buy_hold_values = (df['close'] / df['close'].iloc[0]) * self.initial_capital
        ax2.plot(df.index, buy_hold_values, label='买入持有', alpha=0.7, linewidth=2)
        
        ax2.set_title('策略收益 vs 基准收益')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 回撤分析
        if len(self.portfolio_values) > 1:
            rolling_max = portfolio_series.expanding().max()
            drawdown = (portfolio_series - rolling_max) / rolling_max * 100
            ax3.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
            ax3.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
            ax3.set_title('回撤分析 (%)')
            ax3.grid(True, alpha=0.3)
            ax3.set_ylabel('回撤 (%)')
        
        plt.tight_layout()
        
        if save_plot:
            strategy_name = results['strategy_name'] if results else "backtest"
            plot_path = os.path.join(self.results_dir, f"{strategy_name}_plot.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"回测图表已保存: {plot_path}")
        
        plt.show()
    
    def save_results(self, results):
        """保存回测结果"""
        strategy_name = results['strategy_name']
        
        # 保存详细结果
        results_copy = results.copy()
        
        # 转换不能序列化的对象
        results_copy['trades'] = [
            {
                'timestamp': t['timestamp'].isoformat(),
                'action': t['action'],
                'price': float(t['price']),
                'shares': float(t['shares']),
                'capital': float(t['capital']),
                'portfolio_value': float(t['portfolio_value'])
            }
            for t in results_copy['trades']
        ]
        
        results_copy['portfolio_values'] = [float(v) for v in results_copy['portfolio_values']]
        
        # 保存为JSON
        json_path = os.path.join(self.results_dir, f"{strategy_name}_results.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results_copy, f, ensure_ascii=False, indent=2)
        
        print(f"回测结果已保存: {json_path}")
        
        # 保存交易记录为CSV
        if results['trades']:
            trades_df = pd.DataFrame(results['trades'])
            trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'])
            csv_path = os.path.join(self.results_dir, f"{strategy_name}_trades.csv")
            trades_df.to_csv(csv_path, index=False)
            print(f"交易记录已保存: {csv_path}")
        
        return json_path
    
    def load_results(self, strategy_name):
        """加载回测结果"""
        json_path = os.path.join(self.results_dir, f"{strategy_name}_results.json")
        
        if not os.path.exists(json_path):
            print(f"结果文件不存在: {json_path}")
            return None
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
            
            # 转换时间戳
            for trade in results['trades']:
                trade['timestamp'] = pd.to_datetime(trade['timestamp'])
            
            print(f"成功加载回测结果: {json_path}")
            return results
            
        except Exception as e:
            print(f"加载回测结果失败: {e}")
            return None
    
    def list_results(self):
        """列出所有回测结果"""
        if not os.path.exists(self.results_dir):
            print("回测结果目录不存在")
            return []
        
        result_files = [f for f in os.listdir(self.results_dir) if f.endswith('_results.json')]
        
        if not result_files:
            print("没有回测结果")
            return []
        
        print("回测结果列表:")
        results_info = []
        
        for result_file in sorted(result_files):
            try:
                results = self.load_results(result_file.replace('_results.json', ''))
                if results:
                    info = {
                        'strategy_name': results['strategy_name'],
                        'total_return': results['total_return'],
                        'buy_hold_return': results['buy_hold_return'],
                        'excess_return': results['excess_return'],
                        'num_trades': results['num_trades'],
                        'win_rate': results['win_rate'],
                        'sharpe_ratio': results['sharpe_ratio'],
                        'max_drawdown': results['max_drawdown']
                    }
                    results_info.append(info)
                    
                    print(f"  {results['strategy_name']}:")
                    print(f"    总收益率: {results['total_return']:.2%}")
                    print(f"    超额收益: {results['excess_return']:.2%}")
                    print(f"    夏普比率: {results['sharpe_ratio']:.3f}")
                    print(f"    最大回撤: {results['max_drawdown']:.2%}")
                    print()
                    
            except Exception as e:
                print(f"  {result_file}: 读取失败 - {e}")
        
        return results_info
    
    def compare_strategies(self, strategy_names):
        """比较多个策略的表现"""
        strategies_data = []
        
        for name in strategy_names:
            results = self.load_results(name)
            if results:
                strategies_data.append(results)
        
        if len(strategies_data) < 2:
            print("需要至少两个策略进行比较")
            return
        
        # 创建比较表格
        comparison_df = pd.DataFrame([
            {
                '策略名称': s['strategy_name'],
                '总收益率': f"{s['total_return']:.2%}",
                '基准收益率': f"{s['buy_hold_return']:.2%}",
                '超额收益': f"{s['excess_return']:.2%}",
                '交易次数': s['num_trades'],
                '胜率': f"{s['win_rate']:.2f}%",
                '夏普比率': f"{s['sharpe_ratio']:.3f}",
                '最大回撤': f"{s['max_drawdown']:.2%}",
                '波动率': f"{s['volatility']:.2%}"
            }
            for s in strategies_data
        ])
        
        print("策略比较:")
        print(comparison_df.to_string(index=False))
        
        # 保存比较结果
        comparison_path = os.path.join(self.results_dir, f"strategy_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        comparison_df.to_csv(comparison_path, index=False)
        print(f"\n比较结果已保存: {comparison_path}")
        
        return comparison_df


if __name__ == "__main__":
    # 示例用法
    from data_collector import BinanceDataCollector
    from trading_model import TradingModel
    
    # 加载数据和模型
    collector = BinanceDataCollector()
    df = collector.load_data("BTCUSDT", "1h")
    
    if df is not None:
        model = TradingModel()
        
        # 尝试加载现有模型
        models_info = model.list_models()
        if models_info:
            latest_model = max(models_info, key=lambda x: x['modified_time'])
            model.load_model(latest_model['name'])
            
            # 进行预测
            predictions, _ = model.predict(df)
            
            # 运行回测
            backtest = BacktestEngine()
            results = backtest.run_backtest(df, predictions, strategy_name="test_strategy")
            
            # 绘制结果
            backtest.plot_results(df, results)
            
            # 列出所有结果
            backtest.list_results()
        else:
            print("没有可用的模型，请先训练模型")
    else:
        print("请先运行数据采集模块获取数据")