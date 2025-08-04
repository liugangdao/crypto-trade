# -*- coding: utf-8 -*-
"""
实盘交易模拟模块
负责实时预测和模拟交易
"""

import pandas as pd
import numpy as np
import time
import json
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from data_collector import BinanceDataCollector
from trading_model import TradingModel


def convert_numpy_types(obj):
    """转换numpy类型为Python原生类型，用于JSON序列化"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj


class LiveTradingSimulator:
    """实盘模拟器"""
    
    def __init__(self, model_name=None, initial_capital=10000, data_collector=None, results_dir="live_results"):
        self.model_name = model_name
        self.initial_capital = initial_capital
        self.results_dir = results_dir
        
        # 创建结果目录
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
            print(f"创建实盘结果目录: {self.results_dir}")
        
        # 初始化组件
        self.model = TradingModel()
        self.data_collector = data_collector or BinanceDataCollector()
        
        # 加载模型
        if model_name:
            self.load_model(model_name)
        
        # 初始化投资组合
        self.reset_portfolio()
        
        # 交易记录
        self.trading_log = []
        self.prediction_log = []
    
    def load_model(self, model_name):
        """加载交易模型"""
        try:
            if model_name == "latest":
                models_info = self.model.list_models()
                if not models_info:
                    raise ValueError("没有可用的模型")
                latest_model = max(models_info, key=lambda x: x['modified_time'])
                model_name = latest_model['name']
                print(f"使用最新模型: {model_name}")
            
            self.model.load_model(model_name)
            self.model_name = model_name
            print(f"模型加载成功: {model_name}")
            return True
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False
    
    def reset_portfolio(self):
        """重置投资组合"""
        self.portfolio = {
            'cash': self.initial_capital,
            'positions': 0,
            'last_price': 0,
            'total_value': self.initial_capital,
            'start_time': datetime.now()
        }
        self.trading_log = []
        self.prediction_log = []
        print(f"投资组合已重置，初始资金: ${self.initial_capital:.2f}")
    
    def get_current_prediction(self, symbol="BTCUSDT", interval="1h"):
        """获取当前预测"""
        try:
            # 获取最新数据
            df = self.data_collector.get_klines(symbol=symbol, interval=interval, limit=100)
            
            if df is None:
                return None
            
            # 进行预测
            predictions, probabilities = self.model.predict(df)
            latest_prediction = predictions[-1]
            latest_probs = probabilities[-1]
            
            current_price = df['close'].iloc[-1]
            
            prediction_result = {
                'timestamp': datetime.now(),
                'symbol': symbol,
                'price': current_price,
                'prediction': latest_prediction,
                'probabilities': {
                    '下跌': latest_probs[0],
                    '横盘': latest_probs[1],
                    '上涨': latest_probs[2]
                },
                'prediction_label': ['下跌', '横盘', '上涨'][latest_prediction]
            }
            
            # 记录预测日志
            self.prediction_log.append(prediction_result)
            
            return prediction_result
            
        except Exception as e:
            print(f"获取预测失败: {e}")
            return None
    
    def execute_trade(self, prediction_result, position_size=0.95, transaction_cost=0.001):
        """执行交易"""
        if not prediction_result:
            return False
        
        symbol = prediction_result['symbol']
        price = prediction_result['price']
        prediction = prediction_result['prediction']
        timestamp = prediction_result['timestamp']
        
        trade_executed = False
        
        try:
            # 买入逻辑
            if prediction == 2 and self.portfolio['positions'] == 0:  # 上涨信号且无持仓
                shares_to_buy = (self.portfolio['cash'] * position_size) / price
                cost = shares_to_buy * price * (1 + transaction_cost)
                
                if cost <= self.portfolio['cash']:
                    self.portfolio['cash'] -= cost
                    self.portfolio['positions'] = shares_to_buy
                    self.portfolio['last_price'] = price
                    
                    trade_record = {
                        'timestamp': timestamp,
                        'symbol': symbol,
                        'action': 'BUY',
                        'price': price,
                        'shares': shares_to_buy,
                        'cost': cost,
                        'cash_after': self.portfolio['cash'],
                        'prediction': prediction_result['prediction_label'],
                        'confidence': max(prediction_result['probabilities'].values())
                    }
                    
                    self.trading_log.append(trade_record)
                    trade_executed = True
                    
                    print(f"执行买入: {shares_to_buy:.6f} {symbol} @ ${price:.2f}")
                    print(f"成本: ${cost:.2f}, 剩余现金: ${self.portfolio['cash']:.2f}")
            
            # 卖出逻辑
            elif prediction == 0 and self.portfolio['positions'] > 0:  # 下跌信号且有持仓
                proceeds = self.portfolio['positions'] * price * (1 - transaction_cost)
                profit = proceeds - (self.portfolio['positions'] * self.portfolio['last_price'])
                
                self.portfolio['cash'] += proceeds
                
                trade_record = {
                    'timestamp': timestamp,
                    'symbol': symbol,
                    'action': 'SELL',
                    'price': price,
                    'shares': self.portfolio['positions'],
                    'proceeds': proceeds,
                    'profit': profit,
                    'cash_after': self.portfolio['cash'],
                    'prediction': prediction_result['prediction_label'],
                    'confidence': max(prediction_result['probabilities'].values())
                }
                
                self.trading_log.append(trade_record)
                self.portfolio['positions'] = 0
                trade_executed = True
                
                print(f"执行卖出: {trade_record['shares']:.6f} {symbol} @ ${price:.2f}")
                print(f"收入: ${proceeds:.2f}, 盈亏: ${profit:.2f}")
            
            # 更新组合总价值
            self.portfolio['total_value'] = self.portfolio['cash'] + self.portfolio['positions'] * price
            
            return trade_executed
            
        except Exception as e:
            print(f"交易执行失败: {e}")
            return False
    
    def get_portfolio_status(self, current_price=None):
        """获取投资组合状态"""
        if current_price and self.portfolio['positions'] > 0:
            self.portfolio['total_value'] = self.portfolio['cash'] + self.portfolio['positions'] * current_price
        
        total_return = (self.portfolio['total_value'] - self.initial_capital) / self.initial_capital
        
        status = {
            'cash': self.portfolio['cash'],
            'positions': self.portfolio['positions'],
            'total_value': self.portfolio['total_value'],
            'total_return': total_return,
            'total_trades': len(self.trading_log),
            'current_price': current_price,
            'start_time': self.portfolio['start_time'],
            'duration': datetime.now() - self.portfolio['start_time']
        }
        
        return status
    
    def simulate_trading(self, symbol="BTCUSDT", interval="1h", duration_minutes=60, check_interval=60):
        """模拟实盘交易"""
        print(f"=== 开始模拟交易 ===")
        print(f"交易对: {symbol}")
        print(f"时间间隔: {interval}")
        print(f"持续时间: {duration_minutes} 分钟")
        print(f"检查间隔: {check_interval} 秒")
        print(f"初始资金: ${self.initial_capital:.2f}")
        print(f"使用模型: {self.model_name}")
        print()
        
        if not self.model.is_trained:
            print("模型未训练，无法进行交易模拟")
            return None
        
        start_time = time.time()
        session_name = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        try:
            while time.time() - start_time < duration_minutes * 60:
                # 获取当前预测
                prediction_result = self.get_current_prediction(symbol, interval)
                
                if prediction_result:
                    current_time = prediction_result['timestamp']
                    price = prediction_result['price']
                    prediction_label = prediction_result['prediction_label']
                    probs = prediction_result['probabilities']
                    
                    print(f"\n[{current_time.strftime('%H:%M:%S')}] {symbol}: ${price:.2f}")
                    print(f"预测: {prediction_label}")
                    print(f"概率: 下跌{probs['下跌']:.3f} 横盘{probs['横盘']:.3f} 上涨{probs['上涨']:.3f}")
                    
                    # 执行交易
                    trade_executed = self.execute_trade(prediction_result)
                    
                    # 显示组合状态
                    status = self.get_portfolio_status(price)
                    print(f"组合价值: ${status['total_value']:.2f} (收益率: {status['total_return']:.2%})")
                    
                    if trade_executed:
                        print("✓ 交易已执行")
                    else:
                        print("○ 无交易信号")
                
                # 等待下一次检查
                time.sleep(check_interval)
                
        except KeyboardInterrupt:
            print("\n用户中断交易模拟")
        except Exception as e:
            print(f"\n交易模拟出错: {e}")
        
        # 保存交易记录
        self.save_session(session_name)
        
        # 显示最终结果
        final_status = self.get_portfolio_status()
        print(f"\n=== 模拟交易结束 ===")
        print(f"最终价值: ${final_status['total_value']:.2f}")
        print(f"总收益率: {final_status['total_return']:.2%}")
        print(f"交易次数: {final_status['total_trades']}")
        print(f"持续时间: {final_status['duration']}")
        
        return {
            'session_name': session_name,
            'final_status': final_status,
            'trading_log': self.trading_log,
            'prediction_log': self.prediction_log
        }
    
    def save_session(self, session_name):
        """保存交易会话"""
        session_data = {
            'session_name': session_name,
            'model_name': self.model_name,
            'initial_capital': self.initial_capital,
            'portfolio': {
                'cash': float(self.portfolio['cash']),
                'positions': float(self.portfolio['positions']),
                'total_value': float(self.portfolio['total_value']),
                'start_time': self.portfolio['start_time'].isoformat()
            },
            'trading_log': [],
            'prediction_log': []
        }
        
        # 处理交易记录，确保所有数据类型都可以JSON序列化
        for trade in self.trading_log:
            trade_data = {}
            for key, value in trade.items():
                if key == 'timestamp':
                    trade_data[key] = value.isoformat() if hasattr(value, 'isoformat') else str(value)
                else:
                    trade_data[key] = convert_numpy_types(value)
            session_data['trading_log'].append(trade_data)
        
        # 处理预测记录
        for pred in self.prediction_log:
            pred_data = {}
            for key, value in pred.items():
                if key == 'timestamp':
                    pred_data[key] = value.isoformat() if hasattr(value, 'isoformat') else str(value)
                else:
                    pred_data[key] = convert_numpy_types(value)
            session_data['prediction_log'].append(pred_data)
        
        # 转换整个session_data以确保没有numpy类型
        session_data = convert_numpy_types(session_data)
        
        # 保存为JSON
        json_path = os.path.join(self.results_dir, f"{session_name}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)
        
        print(f"交易会话已保存: {json_path}")
        
        # 保存交易记录为CSV
        if self.trading_log:
            trades_df = pd.DataFrame(self.trading_log)
            trades_df['timestamp'] = pd.to_datetime([t['timestamp'] for t in self.trading_log])
            csv_path = os.path.join(self.results_dir, f"{session_name}_trades.csv")
            trades_df.to_csv(csv_path, index=False)
            print(f"交易记录已保存: {csv_path}")
        
        return json_path
    
    def load_session(self, session_name):
        """加载交易会话"""
        json_path = os.path.join(self.results_dir, f"{session_name}.json")
        
        if not os.path.exists(json_path):
            print(f"会话文件不存在: {json_path}")
            return None
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
            
            print(f"成功加载交易会话: {json_path}")
            return session_data
            
        except Exception as e:
            print(f"加载交易会话失败: {e}")
            return None
    
    def list_sessions(self):
        """列出所有交易会话"""
        if not os.path.exists(self.results_dir):
            print("实盘结果目录不存在")
            return []
        
        session_files = [f for f in os.listdir(self.results_dir) if f.endswith('.json')]
        
        if not session_files:
            print("没有交易会话记录")
            return []
        
        print("交易会话列表:")
        sessions_info = []
        
        for session_file in sorted(session_files):
            try:
                session_data = self.load_session(session_file.replace('.json', ''))
                if session_data:
                    portfolio = session_data['portfolio']
                    total_return = (portfolio['total_value'] - session_data['initial_capital']) / session_data['initial_capital']
                    
                    info = {
                        'session_name': session_data['session_name'],
                        'model_name': session_data['model_name'],
                        'initial_capital': session_data['initial_capital'],
                        'final_value': portfolio['total_value'],
                        'total_return': total_return,
                        'num_trades': len(session_data['trading_log']),
                        'start_time': session_data['portfolio']['start_time']
                    }
                    sessions_info.append(info)
                    
                    print(f"  {session_data['session_name']}:")
                    print(f"    模型: {session_data['model_name']}")
                    print(f"    收益率: {total_return:.2%}")
                    print(f"    交易次数: {len(session_data['trading_log'])}")
                    print(f"    开始时间: {info['start_time']}")
                    print()
                    
            except Exception as e:
                print(f"  {session_file}: 读取失败 - {e}")
        
        return sessions_info


def quick_live_prediction(symbol="BTCUSDT", interval="1h", model_name="latest", proxy=None):
    """快速实盘预测"""
    print(f"=== 快速实盘预测 {symbol} ===")
    
    # 初始化组件
    collector = BinanceDataCollector(proxy=proxy)
    simulator = LiveTradingSimulator(data_collector=collector)
    
    # 加载模型
    if not simulator.load_model(model_name):
        return None
    
    # 获取预测
    prediction_result = simulator.get_current_prediction(symbol, interval)
    
    if prediction_result:
        print(f"时间: {prediction_result['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"价格: ${prediction_result['price']:.2f}")
        print(f"预测: {prediction_result['prediction_label']}")
        print("概率分布:")
        for label, prob in prediction_result['probabilities'].items():
            print(f"  {label}: {prob:.3f}")
        
        return prediction_result
    else:
        print("预测失败")
        return None


if __name__ == "__main__":
    # 示例用法
    proxy = {
        'http': 'http://127.0.0.1:20171',
        'https': 'http://127.0.0.1:20171'
    }
    
    # 快速预测
    result = quick_live_prediction(proxy=proxy)
    
    if result:
        # 创建模拟器并运行短期模拟
        collector = BinanceDataCollector(proxy=proxy)
        simulator = LiveTradingSimulator(
            model_name="latest",
            initial_capital=1000,
            data_collector=collector
        )
        
        # 运行5分钟的模拟交易
        simulator.simulate_trading(
            symbol="BTCUSDT",
            duration_minutes=5,
            check_interval=30
        )
        
        # 列出所有会话
        simulator.list_sessions()