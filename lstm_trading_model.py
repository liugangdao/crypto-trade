# -*- coding: utf-8 -*-
"""
LSTM交易模型模块
基于PyTorch的时间序列预测模型
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 深度学习库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report

from technical_indicators import TechnicalIndicators


class TradingDataset(Dataset):
    """交易数据集类"""
    
    def __init__(self, X, y=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y) if y is not None else None
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


class LSTMModel(nn.Module):
    """LSTM神经网络模型"""
    
    def __init__(self, input_size, hidden_size=128, num_layers=3, num_classes=3, dropout=0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 全连接层
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
        
        # 激活函数
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        # LSTM前向传播
        lstm_out, _ = self.lstm(x)
        
        # 取最后一个时间步的输出
        lstm_out = lstm_out[:, -1, :]
        
        # 全连接层
        out = self.dropout(lstm_out)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)
        
        return out


class  LSTMTradingModel:
    """基于PyTorch LSTM的交易预测模型"""
    
    def __init__(self, model_dir="lstm_models", sequence_length=60, device=None):
        self.model = None
        self.scaler = MinMaxScaler()
        self.feature_columns = None
        self.is_trained = False
        self.model_dir = model_dir
        self.sequence_length = sequence_length
        
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        print(f"使用设备: {self.device}")
        
        # 创建模型目录
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            print(f"创建LSTM模型目录: {self.model_dir}")
    
    def prepare_features(self, df):
        """准备特征数据"""
        # 选择特征列
        feature_cols = TechnicalIndicators.get_feature_columns()
        
        # 过滤存在的列
        available_cols = [col for col in feature_cols if col in df.columns]
        self.feature_columns = available_cols
        
        return df[available_cols]
    
    def create_sequences(self, data, labels=None):
        """创建LSTM输入序列"""
        X, y = [], []
        
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            if labels is not None:
                y.append(labels[i])
        
        return np.array(X), np.array(y) if labels is not None else None
    
    def create_labels(self, df, periods_ahead=1, threshold=0.015):
        """
        创建标签
        
        参数:
        df: 数据DataFrame
        periods_ahead: 预测未来几个周期
        threshold: 涨跌判断阈值（1.5%）
        """
        future_returns = df['close'].shift(-periods_ahead) / df['close'] - 1
        
        # 创建三分类标签：0=下跌, 1=横盘, 2=上涨
        labels = np.where(future_returns > threshold, 2,
                 np.where(future_returns < -threshold, 0, 1))
        
        # 确保标签分布相对均衡
        valid_labels = labels[~np.isnan(labels)]
        if len(valid_labels) > 0:
            label_counts = np.bincount(valid_labels.astype(int))
            print(f"标签分布: 下跌:{label_counts[0] if len(label_counts) > 0 else 0}, "
                  f"横盘:{label_counts[1] if len(label_counts) > 1 else 0}, "
                  f"上涨:{label_counts[2] if len(label_counts) > 2 else 0}")
        
        return labels
    
    def build_model(self, input_size, num_classes=3):
        """构建LSTM模型"""
        model = LSTMModel(
            input_size=input_size,
            hidden_size=128,
            num_layers=3,
            num_classes=num_classes,
            dropout=0.2
        )
        return model.to(self.device)
    
    def train_model(self, df, test_size=0.2,periods_ahead=3, threshold=0.015, epochs=100, batch_size=32, 
                   learning_rate=0.001, model_name=None):
        """训练LSTM模型"""
        print("开始训练PyTorch LSTM模型...")
        
        # 计算技术指标
        df_with_indicators = TechnicalIndicators.calculate_indicators(df)
        
        # 准备特征和标签
        print("准备特征数据...")
        X_features = self.prepare_features(df_with_indicators, normalize=True)
        y_labels = self.create_labels(df_with_indicators, periods_ahead=1, threshold=threshold, auto_balance=True)
        
        # 删除包含NaN的行
        valid_idx = ~(X_features.isnull().any(axis=1) | pd.isna(y_labels))
        X_features_clean = X_features[valid_idx].values
        y_labels_clean = y_labels[valid_idx]
        
        print(f"数据清理: {len(X_features)} -> {len(X_features_clean)} 行")
        
        if len(X_features_clean) < self.sequence_length + 100:
            raise ValueError(f"有效数据不足，至少需要{self.sequence_length + 100}行数据")
        
        # 检查特征数据的质量
        print("特征数据质量检查:")
        print(f"  特征维度: {X_features_clean.shape[1]}")
        print(f"  数据范围: [{X_features_clean.min():.4f}, {X_features_clean.max():.4f}]")
        print(f"  是否包含NaN: {np.isnan(X_features_clean).any()}")
        print(f"  是否包含无穷大: {np.isinf(X_features_clean).any()}")
        
        # 标准化特征 - 使用RobustScaler更稳定
        from sklearn.preprocessing import RobustScaler
        if not hasattr(self, 'feature_scaler'):
            self.feature_scaler = RobustScaler()  # 对异常值更鲁棒
        
        print("开始特征标准化...")
        X_scaled = self.feature_scaler.fit_transform(X_features_clean)
        
        print(f"标准化后数据范围: [{X_scaled.min():.4f}, {X_scaled.max():.4f}]")
        print(f"标准化后数据均值: {X_scaled.mean():.4f}, 标准差: {X_scaled.std():.4f}")
        
        # 创建序列数据
        X_sequences, y_sequences = self.create_sequences(X_scaled, y_labels_clean)
        
        print(f"序列数据形状: X={X_sequences.shape}, y={y_sequences.shape}")
        
        # 时间序列分割（不能随机分割）
        split_idx = int(len(X_sequences) * (1 - test_size))
        X_train, X_test = X_sequences[:split_idx], X_sequences[split_idx:]
        y_train, y_test = y_sequences[:split_idx], y_sequences[split_idx:]
        
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        # 构建模型
        input_size = X_train.shape[2]
        self.model = self.build_model(input_size)
        
        print("模型结构:")
        print(self.model)
        
        # 创建数据加载器
        train_dataset = TradingDataset(X_train, y_train)
        test_dataset = TradingDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=8, verbose=True
        )
        
        # 训练历史记录
        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 15
        
        print("开始训练...")
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # 验证阶段
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()
            
            # 计算平均损失和准确率
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(test_loader)
            train_acc = train_correct / train_total
            val_acc = val_correct / val_total
            
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            train_accuracies.append(train_acc)
            val_accuracies.append(val_acc)
            
            # 学习率调度
            scheduler.step(avg_val_loss)
            
            # 早停检查
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # 保存最佳模型
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            # 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f'Epoch [{epoch+1}/{epochs}], '
                      f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}, '
                      f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}')
            
            # 早停
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
        
        # 恢复最佳模型
        self.model.load_state_dict(best_model_state)
        self.is_trained = True
        
        # 最终评估
        self.model.eval()
        all_predictions = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch_X, _ in test_loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        y_pred = np.array(all_predictions)
        y_pred_proba = np.array(all_probabilities)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n最终模型准确率: {accuracy:.4f}")
        
        # 检查类别分布
        unique_test_labels = np.unique(y_test)
        unique_pred_labels = np.unique(y_pred)
        
        print(f"测试集实际类别: {unique_test_labels}")
        print(f"预测类别: {unique_pred_labels}")
        
        # 分类报告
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
        
        # 自动保存模型
        if model_name is None:
            model_name = f"lstm_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.save_model(model_name, {
            'data_info': {
                'data_length': len(df),
                'feature_count': len(self.feature_columns),
                'sequence_length': self.sequence_length,
                'threshold': threshold,
                'test_size': test_size,
                'epochs_trained': len(train_losses),
                'final_train_loss': train_losses[-1],
                'final_val_loss': val_losses[-1],
                'best_val_loss': best_val_loss
            }
        })
        
        return {
            'model': self.model,
            'accuracy': accuracy,
            'history': {
                'train_loss': train_losses,
                'val_loss': val_losses,
                'train_acc': train_accuracies,
                'val_acc': val_accuracies
            },
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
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
        
        # 准备特征（使用相同的归一化流程）
        X_features = self.prepare_features(df_with_indicators, normalize=True)
        
        # 删除包含NaN的行
        valid_idx = ~X_features.isnull().any(axis=1)
        X_valid = X_features[valid_idx].values
        
        if len(X_valid) < self.sequence_length:
            raise ValueError(f"数据不足，至少需要{self.sequence_length}行有效数据")
        
        # 使用训练时的scaler进行标准化
        if hasattr(self, 'feature_scaler'):
            X_scaled = self.feature_scaler.transform(X_valid)
        else:
            # 兼容旧模型，使用原来的scaler
            X_scaled = self.scaler.transform(X_valid)
        
        # 创建序列（只用于预测，不需要标签）
        X_sequences, _ = self.create_sequences(X_scaled)
        
        if len(X_sequences) == 0:
            raise ValueError("无法创建有效的序列数据")
        
        # 预测
        self.model.eval()
        all_predictions = []
        all_probabilities = []
        
        # 创建数据加载器
        predict_dataset = TradingDataset(X_sequences)
        predict_loader = DataLoader(predict_dataset, batch_size=32, shuffle=False)
        
        with torch.no_grad():
            for batch_X in predict_loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        predictions = np.array(all_predictions)
        probabilities = np.array(all_probabilities)
        
        # 为整个数据集创建预测结果
        full_predictions = np.full(len(df), 1)  # 默认为横盘
        full_probabilities = np.zeros((len(df), 3))
        full_probabilities[:, 1] = 1.0  # 默认横盘概率为1
        
        # 填入有效预测（从sequence_length开始）
        valid_start_idx = np.where(valid_idx)[0][0] + self.sequence_length
        if valid_start_idx < len(df):
            end_idx = min(valid_start_idx + len(predictions), len(df))
            pred_end_idx = end_idx - valid_start_idx
            full_predictions[valid_start_idx:end_idx] = predictions[:pred_end_idx]
            full_probabilities[valid_start_idx:end_idx] = probabilities[:pred_end_idx]
        
        return full_predictions, full_probabilities
    
    def save_model(self, model_name, additional_info=None):
        """保存模型到文件"""
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        # 保存PyTorch模型
        model_path = os.path.join(self.model_dir, f"{model_name}.pth")
        
        # 确保保存时使用正确的编码
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_size': int(self.model.lstm.input_size),
                'hidden_size': int(self.model.hidden_size),
                'num_layers': int(self.model.num_layers),
                'num_classes': int(self.model.fc3.out_features),
                'dropout': float(0.2)
            }
        }
        
        torch.save(save_dict, model_path, pickle_protocol=2)
        
        # 保存其他信息
        model_info = {
            'feature_columns': self.feature_columns,
            'sequence_length': self.sequence_length,
            'is_trained': self.is_trained,
            'save_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': 'PyTorch LSTM',
            'device': str(self.device)
        }
        
        if additional_info:
            model_info.update(additional_info)
        
        # 保存scaler和其他信息
        import joblib
        info_path = os.path.join(self.model_dir, f"{model_name}_info.pkl")
        
        # 保存所有scaler
        scalers_dict = {
            'scaler': self.scaler,  # 保持向后兼容
        }
        
        # 如果有新的feature_scaler，也保存它
        if hasattr(self, 'feature_scaler'):
            scalers_dict['feature_scaler'] = self.feature_scaler
        
        joblib.dump({
            'scalers': scalers_dict,
            'scaler': self.scaler,  # 向后兼容
            'model_info': model_info
        }, info_path)
        
        print(f"PyTorch LSTM模型已保存到: {model_path}")
        print(f"模型信息已保存到: {info_path}")
        return model_path
    
    def load_model(self, model_name):
        """从文件加载模型"""
        if not model_name.endswith('.pth'):
            model_path = os.path.join(self.model_dir, f"{model_name}.pth")
            info_path = os.path.join(self.model_dir, f"{model_name}_info.pkl")
        else:
            model_path = os.path.join(self.model_dir, model_name)
            info_path = os.path.join(self.model_dir, model_name.replace('.pth', '_info.pkl'))
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        if not os.path.exists(info_path):
            raise FileNotFoundError(f"模型信息文件不存在: {info_path}")
        
        try:
            # 加载其他信息
            import joblib
            info_data = joblib.load(info_path)
            
            # 加载scaler（支持新旧格式）
            if 'scalers' in info_data:
                # 新格式
                scalers = info_data['scalers']
                self.scaler = scalers.get('scaler')
                if 'feature_scaler' in scalers:
                    self.feature_scaler = scalers['feature_scaler']
            else:
                # 旧格式，向后兼容
                self.scaler = info_data['scaler']
            
            model_info = info_data['model_info']
            
            self.feature_columns = model_info['feature_columns']
            self.sequence_length = model_info['sequence_length']
            self.is_trained = model_info.get('is_trained', True)
            
            # 加载PyTorch模型，处理编码问题
            try:
                checkpoint = torch.load(model_path, map_location=self.device, encoding='utf-8')
            except UnicodeDecodeError:
                # 如果UTF-8失败，尝试latin-1
                checkpoint = torch.load(model_path, map_location=self.device, encoding='latin-1')
            except Exception:
                # 最后尝试不指定编码
                checkpoint = torch.load(model_path, map_location=self.device)
            
            model_config = checkpoint['model_config']
            
            # 重建模型
            self.model = LSTMModel(
                input_size=model_config['input_size'],
                hidden_size=model_config['hidden_size'],
                num_layers=model_config['num_layers'],
                num_classes=model_config['num_classes'],
                dropout=model_config['dropout']
            ).to(self.device)
            
            # 加载模型权重
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            print(f"成功加载PyTorch LSTM模型: {model_path}")
            print(f"模型类型: {model_info.get('model_type', 'PyTorch LSTM')}")
            print(f"序列长度: {self.sequence_length}")
            print(f"设备: {self.device}")
            print(f"保存时间: {model_info.get('save_time', 'Unknown')}")
            
            if 'data_info' in model_info:
                info = model_info['data_info']
                print(f"训练数据信息: {info}")
            
            return model_info
            
        except Exception as e:
            print(f"加载PyTorch LSTM模型失败: {e}")
            return None
    
    def list_models(self):
        """列出所有保存的模型"""
        if not os.path.exists(self.model_dir):
            print("LSTM模型目录不存在")
            return []
        
        model_files = [f for f in os.listdir(self.model_dir) if f.endswith('.pth')]
        
        if not model_files:
            print("没有保存的LSTM模型")
            return []
        
        print("已保存的LSTM模型:")
        models_info = []
        
        for model_file in sorted(model_files):
            model_path = os.path.join(self.model_dir, model_file)
            info_path = os.path.join(self.model_dir, model_file.replace('.pth', '_info.pkl'))
            
            try:
                size = os.path.getsize(model_path) / 1024  # KB
                mtime = datetime.fromtimestamp(os.path.getmtime(model_path))
                
                info = {
                    'name': model_file,
                    'size_kb': size,
                    'modified_time': mtime,
                    'model_type': 'LSTM'
                }
                
                # 尝试加载详细信息
                if os.path.exists(info_path):
                    import joblib
                    info_data = joblib.load(info_path)
                    model_info = info_data.get('model_info', {})
                    info.update({
                        'save_time': model_info.get('save_time', 'Unknown'),
                        'sequence_length': model_info.get('sequence_length', 'Unknown')
                    })
                
                models_info.append(info)
                
                print(f"  {model_file}")
                print(f"    类型: LSTM")
                print(f"    大小: {size:.1f} KB")
                print(f"    序列长度: {info.get('sequence_length', 'Unknown')}")
                print(f"    保存时间: {info.get('save_time', 'Unknown')}")
                print(f"    修改时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
                print()
                
            except Exception as e:
                print(f"  {model_file}: 读取失败 - {e}")
        
        return models_info


if __name__ == "__main__":
    # 示例用法
    from data_collector import BinanceDataCollector
    
    # 加载数据
    collector = BinanceDataCollector()
    df = collector.load_data("BTCUSDT", "1h")
    
    if df is not None and len(df) > 1000:  # LSTM需要更多数据
        # 训练LSTM模型
        lstm_model = LSTMTradingModel(sequence_length=60)
        results = lstm_model.train_model(df, epochs=50)
        print(f"LSTM训练完成，模型已保存为: {results['saved_model_name']}")
        
        # 列出所有模型
        lstm_model.list_models()
        
        # 进行预测
        predictions, probabilities = lstm_model.predict(df.tail(100))
        print(f"最新预测: {predictions[-1]}")
        print(f"预测概率: {probabilities[-1]}")
    else:
        print("数据不足或请先运行数据采集模块获取更多数据（LSTM需要至少1000行数据）")