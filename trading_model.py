# -*- coding: utf-8 -*-
"""
交易模型模块
负责模型训练、预测和管理
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 机器学习库
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from technical_indicators import TechnicalIndicators


class TradingModel:
    """交易预测模型"""
    
    def __init__(self, model_dir="models"):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_trained = False
        self.model_dir = model_dir
        
        # 创建模型目录
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            print(f"创建模型目录: {self.model_dir}")
    
    def prepare_features(self, df):
        """准备特征数据"""
        # 选择特征列
        feature_cols = TechnicalIndicators.get_feature_columns()
        
        # 过滤存在的列
        available_cols = [col for col in feature_cols if col in df.columns]
        self.feature_columns = available_cols
        
        return df[available_cols]
    
    def create_labels(self, df, periods_ahead=1, threshold=0.02):
        """
        创建标签
        
        参数:
        df: 数据DataFrame
        periods_ahead: 预测未来几个周期
        threshold: 涨跌判断阈值（2%）
        """
        future_returns = df['close'].shift(-periods_ahead) / df['close'] - 1
        
        # 创建三分类标签：0=下跌, 1=横盘, 2=上涨
        labels = np.where(future_returns > threshold, 2,
                 np.where(future_returns < -threshold, 0, 1))
        
        # 确保标签分布相对均衡
        label_counts = np.bincount(labels[~np.isnan(labels)])
        print(f"标签分布: 下跌:{label_counts[0] if len(label_counts) > 0 else 0}, "
              f"横盘:{label_counts[1] if len(label_counts) > 1 else 0}, "
              f"上涨:{label_counts[2] if len(label_counts) > 2 else 0}")
        
        return labels
    
    def train_model(self, df, test_size=0.2, threshold=0.0015, model_name=None):
        """训练模型"""
        print("开始训练模型...")
        
        # 计算技术指标
        df_with_indicators = TechnicalIndicators.calculate_indicators(df)
        
        # 准备特征和标签
        X = self.prepare_features(df_with_indicators)
        y = self.create_labels(df_with_indicators, threshold=threshold)
        
        # 删除包含NaN的行
        valid_idx = ~(X.isnull().any(axis=1) | pd.isna(y))
        X = X[valid_idx]
        y = y[valid_idx]
        
        if len(X) < 100:
            raise ValueError("有效数据不足，无法训练模型")
        
        # 检查标签分布
        unique_labels = np.unique(y)
        label_counts = np.bincount(y)
        print(f"最终标签分布: {dict(zip(unique_labels, label_counts[unique_labels]))}")
        
        # 时间序列分割
        tscv = TimeSeriesSplit(n_splits=3)
        
        # 训练测试分割
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 训练集成模型
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        best_score = 0
        best_model = None
        best_model_name = None
        
        for name, model in models.items():
            try:
                print(f"训练 {name}...")
                model.fit(X_train_scaled, y_train)
                score = model.score(X_test_scaled, y_test)
                print(f"{name} 准确率: {score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_model_name = name
            except Exception as e:
                print(f"{name} 训练失败: {e}")
                continue
        
        if best_model is None:
            raise ValueError("所有模型训练失败")
        
        self.model = best_model
        self.is_trained = True
        
        print(f"\n最佳模型: {best_model_name}")
        
        # 评估模型
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"最佳模型准确率: {accuracy:.4f}")
        
        # 检查测试集中实际存在的类别
        unique_test_labels = np.unique(y_test)
        unique_pred_labels = np.unique(y_pred)
        
        print(f"测试集实际类别: {unique_test_labels}")
        print(f"预测类别: {unique_pred_labels}")
        
        # 动态创建标签名称
        existing_labels = sorted(set(unique_test_labels) | set(unique_pred_labels))
        
        label_names = []
        for label in existing_labels:
            if label == 0:
                label_names.append('下跌')
            elif label == 1:
                label_names.append('横盘')
            elif label == 2:
                label_names.append('上涨')
        
        print("\n分类报告:")
        try:
            print(classification_report(y_test, y_pred, 
                                      labels=existing_labels,
                                      target_names=label_names,
                                      zero_division=0))
        except Exception as e:
            print(f"分类报告生成失败: {e}")
            # 简单显示准确率信息
            for i, label_name in enumerate(label_names):
                if existing_labels[i] in unique_test_labels:
                    test_count = np.sum(y_test == existing_labels[i])
                    pred_count = np.sum(y_pred == existing_labels[i])
                    print(f"{label_name}: 实际{test_count}个, 预测{pred_count}个")
        
        # 自动保存模型
        if model_name is None:
            model_name = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.save_model(model_name, {
            'data_info': {
                'data_length': len(df),
                'feature_count': len(self.feature_columns),
                'threshold': threshold,
                'test_size': test_size
            }
        })
        
        return {
            'model': self.model,
            'model_name': best_model_name,
            'accuracy': accuracy,
            'X_test': X_test_scaled,
            'y_test': y_test,
            'y_pred': y_pred,
            'existing_labels': existing_labels,
            'label_names': label_names,
            'saved_model_name': model_name
        }
    
    def predict(self, df):
        """进行预测"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        # 计算技术指标
        df_with_indicators = TechnicalIndicators.calculate_indicators(df)
        
        # 准备特征
        X = self.prepare_features(df_with_indicators)
        
        # 删除包含NaN的行
        valid_idx = ~X.isnull().any(axis=1)
        X_valid = X[valid_idx]
        
        if len(X_valid) == 0:
            raise ValueError("没有有效的特征数据用于预测")
        
        # 标准化
        X_scaled = self.scaler.transform(X_valid)
        
        # 预测
        predictions = self.model.predict(X_scaled)
        
        try:
            probabilities = self.model.predict_proba(X_scaled)
        except Exception as e:
            print(f"获取预测概率失败: {e}")
            # 创建假的概率分布
            n_samples = len(predictions)
            probabilities = np.zeros((n_samples, 3))
            for i, pred in enumerate(predictions):
                probabilities[i, pred] = 1.0
        
        # 为无效行填充默认预测值
        full_predictions = np.full(len(df), 1)  # 默认为横盘
        full_probabilities = np.zeros((len(df), 3))
        full_probabilities[:, 1] = 1.0  # 默认横盘概率为1
        
        # 填入有效预测
        full_predictions[valid_idx] = predictions
        full_probabilities[valid_idx] = probabilities
        
        return full_predictions, full_probabilities 
   
    def save_model(self, model_name, additional_info=None):
        """保存模型到文件"""
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        model_info = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'is_trained': self.is_trained,
            'save_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': type(self.model).__name__
        }
        
        if additional_info:
            model_info.update(additional_info)
        
        filepath = os.path.join(self.model_dir, f"{model_name}.pkl")
        joblib.dump(model_info, filepath)
        print(f"模型已保存到: {filepath}")
        return filepath
    
    def load_model(self, model_name):
        """从文件加载模型"""
        if not model_name.endswith('.pkl'):
            model_name += '.pkl'
        
        filepath = os.path.join(self.model_dir, model_name)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        try:
            model_info = joblib.load(filepath)
            
            self.model = model_info['model']
            self.scaler = model_info['scaler']
            self.feature_columns = model_info['feature_columns']
            self.is_trained = model_info.get('is_trained', True)
            
            print(f"成功加载模型: {filepath}")
            print(f"模型类型: {model_info.get('model_type', 'Unknown')}")
            print(f"保存时间: {model_info.get('save_time', 'Unknown')}")
            
            if 'data_info' in model_info:
                info = model_info['data_info']
                print(f"训练数据信息: {info}")
            
            return model_info
            
        except Exception as e:
            print(f"加载模型失败: {e}")
            return None
    
    def list_models(self):
        """列出所有保存的模型"""
        if not os.path.exists(self.model_dir):
            print("模型目录不存在")
            return []
        
        model_files = [f for f in os.listdir(self.model_dir) if f.endswith('.pkl')]
        
        if not model_files:
            print("没有保存的模型")
            return []
        
        print("已保存的模型:")
        models_info = []
        
        for model_file in sorted(model_files):
            filepath = os.path.join(self.model_dir, model_file)
            try:
                model_info = joblib.load(filepath)
                size = os.path.getsize(filepath) / 1024  # KB
                mtime = datetime.fromtimestamp(os.path.getmtime(filepath))
                
                info = {
                    'name': model_file,
                    'size_kb': size,
                    'modified_time': mtime,
                    'model_type': model_info.get('model_type', 'Unknown'),
                    'save_time': model_info.get('save_time', 'Unknown')
                }
                
                models_info.append(info)
                
                print(f"  {model_file}")
                print(f"    类型: {info['model_type']}")
                print(f"    大小: {size:.1f} KB")
                print(f"    保存时间: {info['save_time']}")
                print(f"    修改时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
                print()
                
            except Exception as e:
                print(f"  {model_file}: 读取失败 - {e}")
        
        return models_info
    
    def delete_model(self, model_name):
        """删除模型文件"""
        if not model_name.endswith('.pkl'):
            model_name += '.pkl'
        
        filepath = os.path.join(self.model_dir, model_name)
        
        if not os.path.exists(filepath):
            print(f"模型文件不存在: {filepath}")
            return False
        
        try:
            os.remove(filepath)
            print(f"模型已删除: {filepath}")
            return True
        except Exception as e:
            print(f"删除模型失败: {e}")
            return False
    
    def get_model_info(self):
        """获取当前模型信息"""
        if not self.is_trained:
            return {"status": "未训练"}
        
        return {
            "status": "已训练",
            "model_type": type(self.model).__name__,
            "feature_count": len(self.feature_columns) if self.feature_columns else 0,
            "feature_columns": self.feature_columns
        }


def quick_prediction(symbol="BTCUSDT", interval="1h", model_name="latest", proxy=None):
    """快速预测函数"""
    print(f"=== 快速预测 {symbol} ===")
    
    from data_collector import BinanceDataCollector
    
    # 初始化模型和数据采集器
    model = TradingModel()
    collector = BinanceDataCollector(proxy=proxy)
    
    # 加载模型
    if model_name == "latest":
        # 找到最新的模型
        models_info = model.list_models()
        if not models_info:
            print("没有可用的模型，请先训练模型")
            return None
        
        # 按修改时间排序，选择最新的
        latest_model = max(models_info, key=lambda x: x['modified_time'])
        model_name = latest_model['name']
        print(f"使用最新模型: {model_name}")
    
    model_info = model.load_model(model_name)
    if model_info is None:
        print("模型加载失败")
        return None
    
    # 获取最新数据
    df = collector.get_klines(symbol=symbol, interval=interval, limit=100)
    if df is None:
        print("获取数据失败")
        return None
    
    # 进行预测
    predictions, probabilities = model.predict(df)
    latest_prediction = predictions[-1]
    latest_probs = probabilities[-1]
    
    current_price = df['close'].iloc[-1]
    prediction_labels = ['下跌', '横盘', '上涨']
    
    print(f"当前价格: ${current_price:.2f}")
    print(f"预测结果: {prediction_labels[latest_prediction]}")
    print("预测概率:")
    for i, label in enumerate(prediction_labels):
        print(f"  {label}: {latest_probs[i]:.3f}")
    
    return {
        'price': current_price,
        'prediction': latest_prediction,
        'probabilities': latest_probs,
        'prediction_label': prediction_labels[latest_prediction],
        'model_name': model_name
    }


if __name__ == "__main__":
    # 示例用法
    from data_collector import BinanceDataCollector
    
    # 加载数据
    collector = BinanceDataCollector()
    df = collector.load_data("BTCUSDT", "1h")
    
    if df is not None:
        # 训练模型
        model = TradingModel()
        results = model.train_model(df)
        print(f"训练完成，模型已保存为: {results['saved_model_name']}")
        
        # 列出所有模型
        model.list_models()
        
        # 进行预测
        predictions, probabilities = model.predict(df.tail(10))
        print(f"最新预测: {predictions[-1]}")
    else:
        print("请先运行数据采集模块获取数据")