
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

class BinanceDataCollector:
    """Binance数据采集器"""
    
    def __init__(self, proxy=None, timeout=10, data_dir="data"):
        """
        初始化数据采集器
        
        参数:
        proxy: 代理配置，格式如 {'http': 'http://127.0.0.1:7890', 'https': 'http://127.0.0.1:7890'}
               或字符串格式 'http://127.0.0.1:7890'
        timeout: 请求超时时间，默认10秒
        data_dir: 数据保存目录，默认"data"
        """
        self.base_url = "https://api.binance.com/api/v3"
        self.timeout = timeout
        self.data_dir = data_dir
        
        # 创建数据目录
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            print(f"创建数据目录: {self.data_dir}")
        
        # 配置代理
        if proxy:
            if isinstance(proxy, str):
                self.proxies = {'http': proxy, 'https': proxy}
            elif isinstance(proxy, dict):
                self.proxies = proxy
            else:
                raise ValueError("代理格式错误，请使用字符串或字典格式")
        else:
            self.proxies = None
        
        # 配置请求会话
        self.session = requests.Session()
        if self.proxies:
            self.session.proxies.update(self.proxies)
            print(f"已配置代理: {self.proxies}")
        
        # 设置请求头
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'application/json',
            'Accept-Language': 'en-US,en;q=0.9',
        })
    
    def get_klines_batch(self, symbol="BTCUSDT", interval="1h", start_time=None, end_time=None, retries=3):
        """
        批量获取K线数据，支持长时间范围
        
        参数:
        symbol: 交易对，默认BTCUSDT
        interval: 时间间隔，默认1h
        start_time: 开始时间，格式："2023-01-01" 或 datetime对象
        end_time: 结束时间，格式："2024-01-01" 或 datetime对象
        retries: 重试次数，默认3次
        """
        # 处理时间参数
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
        if isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        
        # 如果没有指定时间范围，默认获取最近30天数据
        if start_time is None:
            start_time = datetime.now() - timedelta(days=30)
        if end_time is None:
            end_time = datetime.now()
        
        print(f"开始获取 {symbol} 数据，时间范围: {start_time} 到 {end_time}")
        
        # 计算需要的请求次数（每次最多1000条）
        interval_minutes = {
            '1m': 1, '3m': 3, '5m': 5, '15m': 15, '30m': 30,
            '1h': 60, '2h': 120, '4h': 240, '6h': 360, '8h': 480, '12h': 720,
            '1d': 1440, '3d': 4320, '1w': 10080, '1M': 43200
        }
        
        interval_min = interval_minutes.get(interval, 60)
        total_minutes = int((end_time - start_time).total_seconds() / 60)
        total_candles = total_minutes // interval_min
        batches_needed = (total_candles // 1000) + 1
        
        print(f"预计需要 {batches_needed} 批次请求，总计约 {total_candles} 根K线")
        
        all_data = []
        current_start = start_time
        
        for batch in range(batches_needed):
            if current_start >= end_time:
                break
                
            # 计算当前批次的结束时间
            current_end = min(current_start + timedelta(minutes=1000 * interval_min), end_time)
            
            print(f"正在获取批次 {batch + 1}/{batches_needed}: {current_start.strftime('%Y-%m-%d %H:%M')} - {current_end.strftime('%Y-%m-%d %H:%M')}")
            
            # 获取当前批次数据
            batch_data = self._get_klines_single_batch(
                symbol, interval, current_start, current_end, retries
            )
            
            if batch_data is not None and len(batch_data) > 0:
                all_data.append(batch_data)
                current_start = batch_data.index[-1] + timedelta(minutes=interval_min)
            else:
                print(f"批次 {batch + 1} 获取失败")
                current_start = current_end
            
            # 避免请求过于频繁
            time.sleep(0.5)
        
        if not all_data:
            print("未能获取任何数据")
            return None
        
        # 合并所有数据
        combined_df = pd.concat(all_data, ignore_index=False)
        combined_df = combined_df.sort_index().drop_duplicates()
        
        print(f"成功获取 {len(combined_df)} 条数据")
        return combined_df
    
    def _get_klines_single_batch(self, symbol, interval, start_time, end_time, retries=3):
        """获取单个批次的K线数据"""
        url = f"{self.base_url}/klines"
        params = {
            'symbol': symbol,
            'interval': interval,
            'startTime': int(start_time.timestamp() * 1000),
            'endTime': int(end_time.timestamp() * 1000),
            'limit': 1000
        }
        
        for attempt in range(retries):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    return None
                
                # 转换为DataFrame
                df = pd.DataFrame(data, columns=[
                    'timestamp', 'open', 'high', 'low', 'close', 'volume',
                    'close_time', 'quote_asset_volume', 'number_of_trades',
                    'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume',
                    'ignore'
                ])
                
                # 转换数据类型
                numeric_columns = ['open', 'high', 'low', 'close', 'volume']
                for col in numeric_columns:
                    df[col] = pd.to_numeric(df[col])
                
                # 转换时间戳
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                
                return df[numeric_columns]
                
            except Exception as e:
                print(f"批次请求失败 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt == retries - 1:
                    return None
                time.sleep(2)
        
        return None
    def get_klines(self, symbol="BTCUSDT", interval="1h", limit=1000, retries=3):
        """
        获取K线数据（单次请求，限制1000条）
        
        参数:
        symbol: 交易对，默认BTCUSDT
        interval: 时间间隔，默认1h
        limit: 数据量，最大1000
        retries: 重试次数，默认3次
        """
        url = f"{self.base_url}/klines"
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        
        for attempt in range(retries):
            try:
                print(f"正在获取 {symbol} 数据... (尝试 {attempt + 1}/{retries})")
                
                response = self.session.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                data = response.json()
                
                # 转换为DataFrame
                df = pd.DataFrame(data, columns=[
                    'timestamp', 'open', 'high', 'low', 'close', 'volume',
                    'close_time', 'quote_asset_volume', 'number_of_trades',
                    'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume',
                    'ignore'
                ])
                
                # 转换数据类型
                numeric_columns = ['open', 'high', 'low', 'close', 'volume']
                for col in numeric_columns:
                    df[col] = pd.to_numeric(df[col])
                
                # 转换时间戳
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                
                print(f"成功获取 {len(df)} 条数据")
                return df[numeric_columns]
                
            except requests.exceptions.ProxyError as e:
                print(f"代理连接失败 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt == retries - 1:
                    print("所有重试均失败，请检查代理配置")
                    return None
                time.sleep(2)
                
            except requests.exceptions.Timeout as e:
                print(f"请求超时 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt == retries - 1:
                    print("请求超时，请检查网络连接")
                    return None
                time.sleep(2)
                
            except requests.exceptions.RequestException as e:
                print(f"请求失败 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt == retries - 1:
                    print("数据采集失败")
                    return None
                time.sleep(2)
                
            except Exception as e:
                print(f"未知错误 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt == retries - 1:
                    return None
                time.sleep(2)
        
        return None
    
    def save_data(self, df, symbol, interval, start_time=None, end_time=None):
        """
        保存数据到本地文件
        
        参数:
        df: 数据DataFrame
        symbol: 交易对
        interval: 时间间隔
        start_time: 数据开始时间
        end_time: 数据结束时间
        """
        if df is None or len(df) == 0:
            print("没有数据需要保存")
            return None
        
        # 生成文件名
        if start_time and end_time:
            start_str = start_time.strftime('%Y%m%d') if isinstance(start_time, datetime) else pd.to_datetime(start_time).strftime('%Y%m%d')
            end_str = end_time.strftime('%Y%m%d') if isinstance(end_time, datetime) else pd.to_datetime(end_time).strftime('%Y%m%d')
            filename = f"{symbol}_{interval}_{start_str}_to_{end_str}.csv"
        else:
            # 使用数据的实际时间范围
            start_str = df.index[0].strftime('%Y%m%d')
            end_str = df.index[-1].strftime('%Y%m%d')
            filename = f"{symbol}_{interval}_{start_str}_to_{end_str}.csv"
        
        filepath = os.path.join(self.data_dir, filename)
        
        # 保存数据
        df.to_csv(filepath)
        print(f"数据已保存到: {filepath}")
        return filepath
    
    def load_data(self, symbol, interval, start_time=None, end_time=None):
        """
        从本地文件加载数据
        
        参数:
        symbol: 交易对
        interval: 时间间隔
        start_time: 数据开始时间
        end_time: 数据结束时间
        """
        # 尝试查找匹配的文件
        pattern = f"{symbol}_{interval}_"
        matching_files = []
        
        if os.path.exists(self.data_dir):
            for filename in os.listdir(self.data_dir):
                if filename.startswith(pattern) and filename.endswith('.csv'):
                    matching_files.append(filename)
        
        if not matching_files:
            print(f"未找到 {symbol} {interval} 的本地数据文件")
            return None
        
        # 如果有多个文件，选择最新的
        matching_files.sort(reverse=True)
        latest_file = matching_files[0]
        filepath = os.path.join(self.data_dir, latest_file)
        
        try:
            df = pd.read_csv(filepath, index_col=0, parse_dates=True)
            print(f"成功加载本地数据: {filepath}")
            print(f"数据时间范围: {df.index[0]} 到 {df.index[-1]}, 共 {len(df)} 条记录")
            
            # 如果指定了时间范围，进行过滤
            if start_time:
                start_time = pd.to_datetime(start_time)
                df = df[df.index >= start_time]
            
            if end_time:
                end_time = pd.to_datetime(end_time)
                df = df[df.index <= end_time]
            
            return df
            
        except Exception as e:
            print(f"加载本地数据失败: {e}")
            return None
    
    def get_or_update_data(self, symbol="BTCUSDT", interval="1h", start_time=None, end_time=None, force_update=False):
        """
        获取或更新数据（优先使用本地数据，不存在时从API获取）
        
        参数:
        symbol: 交易对
        interval: 时间间隔
        start_time: 开始时间
        end_time: 结束时间
        force_update: 是否强制更新，默认False
        """
        if not force_update:
            # 尝试加载本地数据
            local_data = self.load_data(symbol, interval, start_time, end_time)
            
            if local_data is not None:
                # 检查数据是否需要更新
                data_end_time = local_data.index[-1]
                current_time = datetime.now()
                
                # 如果本地数据较新（1小时内），直接使用
                if (current_time - data_end_time).total_seconds() < 3600*9:  # 1小时
                    print("使用本地缓存数据")
                    return local_data
                else:
                    print("本地数据较旧，将更新最新数据")
        
        # 从API获取数据
        print("正在从API获取数据...")
        if start_time or end_time:
            df = self.get_klines_batch(symbol, interval, start_time, end_time)
        else:
            df = self.get_klines(symbol, interval, limit=1000)
        
        if df is not None:
            # 保存数据到本地
            self.save_data(df, symbol, interval, start_time, end_time)
        
        return df
    
    def list_local_data(self):
        """列出所有本地数据文件"""
        if not os.path.exists(self.data_dir):
            print("数据目录不存在")
            return
        
        files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        
        if not files:
            print("没有本地数据文件")
            return
        
        print("本地数据文件:")
        for file in sorted(files):
            filepath = os.path.join(self.data_dir, file)
            size = os.path.getsize(filepath) / 1024  # KB
            mtime = datetime.fromtimestamp(os.path.getmtime(filepath))
            print(f"  {file} ({size:.1f} KB, 修改时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')})")
    
    def clean_old_data(self, days_to_keep=30):
        """清理旧的本地数据文件"""
        if not os.path.exists(self.data_dir):
            return
        
        cutoff_time = time.time() - (days_to_keep * 24 * 3600)
        removed_count = 0
        
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.csv'):
                filepath = os.path.join(self.data_dir, filename)
                if os.path.getmtime(filepath) < cutoff_time:
                    os.remove(filepath)
                    removed_count += 1
                    print(f"删除旧文件: {filename}")
        
        print(f"清理完成，删除了 {removed_count} 个文件")
    
    def get_ticker_24hr(self, symbol="BTCUSDT", retries=3):
        """获取24小时价格变动统计"""
        url = f"{self.base_url}/ticker/24hr"
        params = {'symbol': symbol}
        
        for attempt in range(retries):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                return response.json()
                
            except requests.exceptions.RequestException as e:
                print(f"获取24小时统计失败 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt == retries - 1:
                    return None
                time.sleep(2)
        
        return None
    
    def test_connection(self):
        """测试API连接"""
        url = f"{self.base_url}/ping"
        try:
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            print("API连接测试成功")
            return True
        except Exception as e:
            print(f"API连接测试失败: {e}")
            return False
    
    def get_server_time(self):
        """获取服务器时间"""
        url = f"{self.base_url}/time"
        try:
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            server_time = response.json()['serverTime']
            return pd.to_datetime(server_time, unit='ms')
        except Exception as e:
            print(f"获取服务器时间失败: {e}")
            return None

class TechnicalIndicators:
    """技术指标计算器"""
    
    @staticmethod
    def calculate_indicators(df):
        """
        计算技术指标
        
        参数:
        df: 包含OHLCV数据的DataFrame
        """
        df = df.copy()
        
        # 价格相关指标
        df['sma_20'] = talib.SMA(df['close'], timeperiod=20)
        df['sma_50'] = talib.SMA(df['close'], timeperiod=50)
        df['ema_12'] = talib.EMA(df['close'], timeperiod=12)
        df['ema_26'] = talib.EMA(df['close'], timeperiod=26)
        
        # MACD
        df['macd'], df['macd_signal'], df['macd_hist'] = talib.MACD(df['close'])
        
        # RSI
        df['rsi'] = talib.RSI(df['close'], timeperiod=14)
        
        # 布林带
        df['bb_upper'], df['bb_middle'], df['bb_lower'] = talib.BBANDS(df['close'])
        
        # 随机指标
        df['slowk'], df['slowd'] = talib.STOCH(df['high'], df['low'], df['close'])
        
        # 威廉指标
        df['willr'] = talib.WILLR(df['high'], df['low'], df['close'])
        
        # ADX
        df['adx'] = talib.ADX(df['high'], df['low'], df['close'])
        
        # CCI
        df['cci'] = talib.CCI(df['high'], df['low'], df['close'])
        
        # 成交量指标
        df['volume_sma'] = talib.SMA(df['volume'], timeperiod=20)
        df['ad'] = talib.AD(df['high'], df['low'], df['close'], df['volume'])
        
        # 价格变化
        df['price_change'] = df['close'].pct_change()
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        
        # 波动率
        df['volatility'] = df['price_change'].rolling(window=20).std()
        
        # 价格位置
        df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        
        return df

class TradingModel:
    """交易预测模型"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_trained = False
    
    def prepare_features(self, df):
        """准备特征数据"""
        # 选择特征列
        feature_cols = [
            'sma_20', 'sma_50', 'ema_12', 'ema_26', 'macd', 'macd_signal', 
            'macd_hist', 'rsi', 'bb_upper', 'bb_middle', 'bb_lower',
            'slowk', 'slowd', 'willr', 'adx', 'cci', 'volume_sma',
            'price_change', 'high_low_ratio', 'close_open_ratio',
            'volatility', 'price_position'
        ]
        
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
        print(f"原始标签分布: 下跌:{label_counts[0] if len(label_counts) > 0 else 0}, "
              f"横盘:{label_counts[1] if len(label_counts) > 1 else 0}, "
              f"上涨:{label_counts[2] if len(label_counts) > 2 else 0}")
        
        
        
        return labels
    
    def train_model(self, df, test_size=0.2):
        """训练模型"""
        # 计算技术指标
        df_with_indicators = TechnicalIndicators.calculate_indicators(df)
        
        # 准备特征和标签
        X = self.prepare_features(df_with_indicators)
        y = self.create_labels(df_with_indicators, threshold= 0.0015)
        
        # 删除包含NaN的行
        valid_idx = ~(X.isnull().any(axis=1) | pd.isna(y))
        X = X[valid_idx]
        y = y[valid_idx]
        
        if len(X) < 100:
            raise ValueError("有效数据不足，无法训练模型")
        
        # 检查标签分布
        unique_labels = np.unique(y)
        label_counts = np.bincount(y)
        print(f"标签分布: {dict(zip(unique_labels, label_counts[unique_labels]))}")
        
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
        all_possible_labels = [0, 1, 2]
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
        
        return {
            'model': self.model,
            'accuracy': accuracy,
            'X_test': X_test_scaled,
            'y_test': y_test,
            'y_pred': y_pred,
            'existing_labels': existing_labels,
            'label_names': label_names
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
            n_classes = len(np.unique(predictions))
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

class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, initial_capital=10000):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = 0
        self.trades = []
        self.portfolio_values = []
    
    def run_backtest(self, df, predictions, transaction_cost=0.001):
        """
        运行回测
        
        参数:
        df: 价格数据
        predictions: 模型预测结果
        transaction_cost: 交易成本
        """
        self.capital = self.initial_capital
        self.positions = 0
        self.trades = []
        self.portfolio_values = []
        
        for i in range(1, len(df)):
            current_price = df['close'].iloc[i]
            prediction = predictions[i-1] if i-1 < len(predictions) else 1
            
            # 交易逻辑
            if prediction == 2 and self.positions == 0:  # 买入信号
                shares_to_buy = (self.capital * 0.95) / current_price  # 95%资金买入
                cost = shares_to_buy * current_price * (1 + transaction_cost)
                
                if cost <= self.capital:
                    self.positions = shares_to_buy
                    self.capital -= cost
                    self.trades.append({
                        'timestamp': df.index[i],
                        'action': 'BUY',
                        'price': current_price,
                        'shares': shares_to_buy,
                        'capital': self.capital
                    })
            
            elif prediction == 0 and self.positions > 0:  # 卖出信号
                proceeds = self.positions * current_price * (1 - transaction_cost)
                self.capital += proceeds
                self.trades.append({
                    'timestamp': df.index[i],
                    'action': 'SELL',
                    'price': current_price,
                    'shares': self.positions,
                    'capital': self.capital
                })
                self.positions = 0
            
            # 计算当前组合价值
            portfolio_value = self.capital + self.positions * current_price
            self.portfolio_values.append(portfolio_value)
        
        # 计算最终收益
        final_value = self.capital + self.positions * df['close'].iloc[-1]
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        return {
            'final_value': final_value,
            'total_return': total_return,
            'trades': self.trades,
            'portfolio_values': self.portfolio_values
        }
    
    def plot_results(self, df, benchmark_returns=None):
        """绘制回测结果"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # 价格走势和交易点
        ax1.plot(df.index, df['close'], label='价格', alpha=0.7)
        
        buy_trades = [t for t in self.trades if t['action'] == 'BUY']
        sell_trades = [t for t in self.trades if t['action'] == 'SELL']
        
        if buy_trades:
            buy_timestamps = [t['timestamp'] for t in buy_trades]
            buy_prices = [t['price'] for t in buy_trades]
            ax1.scatter(buy_timestamps, buy_prices, color='green', marker='^', 
                       s=100, label='买入', zorder=5)
        
        if sell_trades:
            sell_timestamps = [t['timestamp'] for t in sell_trades]
            sell_prices = [t['price'] for t in sell_trades]
            ax1.scatter(sell_timestamps, sell_prices, color='red', marker='v', 
                       s=100, label='卖出', zorder=5)
        
        ax1.set_title('价格走势和交易信号')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 组合价值
        ax2.plot(df.index[1:], self.portfolio_values, label='策略收益', linewidth=2)
        
        if benchmark_returns is not None:
            ax2.plot(df.index, benchmark_returns, label='基准收益', alpha=0.7)
        
        ax2.set_title('组合价值变化')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

class LiveTradingSimulator:
    """实盘模拟器"""
    
    def __init__(self, model, data_collector):
        self.model = model
        self.data_collector = data_collector
        self.portfolio = {
            'cash': 10000,
            'positions': 0,
            'last_price': 0
        }
    
    def get_current_prediction(self, symbol="BTCUSDT"):
        """获取当前预测"""
        # 获取最新数据
        df = self.data_collector.get_klines(symbol=symbol, limit=100)
        
        if df is None:
            return None
        
        # 进行预测
        predictions, probabilities = self.model.predict(df)
        latest_prediction = predictions[-1]
        latest_probs = probabilities[-1]
        
        current_price = df['close'].iloc[-1]
        
        return {
            'timestamp': datetime.now(),
            'price': current_price,
            'prediction': latest_prediction,
            'probabilities': {
                '下跌': latest_probs[0],
                '横盘': latest_probs[1],
                '上涨': latest_probs[2]
            }
        }
    
    def simulate_trading(self, symbol="BTCUSDT", duration_minutes=60):
        """模拟实盘交易"""
        print(f"开始模拟交易 {symbol}，持续 {duration_minutes} 分钟")
        print(f"初始资金: ${self.portfolio['cash']:.2f}")
        
        start_time = time.time()
        
        while time.time() - start_time < duration_minutes * 60:
            try:
                result = self.get_current_prediction(symbol)
                
                if result:
                    prediction = result['prediction']
                    price = result['price']
                    probs = result['probabilities']
                    
                    print(f"\n时间: {result['timestamp'].strftime('%H:%M:%S')}")
                    print(f"当前价格: ${price:.2f}")
                    print(f"预测: {['下跌', '横盘', '上涨'][prediction]}")
                    print(f"概率: 下跌{probs['下跌']:.3f} 横盘{probs['横盘']:.3f} 上涨{probs['上涨']:.3f}")
                    
                    # 模拟交易逻辑
                    if prediction == 2 and self.portfolio['positions'] == 0:  # 买入
                        shares = (self.portfolio['cash'] * 0.95) / price
                        cost = shares * price
                        self.portfolio['cash'] -= cost
                        self.portfolio['positions'] = shares
                        self.portfolio['last_price'] = price
                        print(f"执行买入: {shares:.6f} 股，成本 ${cost:.2f}")
                    
                    elif prediction == 0 and self.portfolio['positions'] > 0:  # 卖出
                        proceeds = self.portfolio['positions'] * price
                        profit = proceeds - (self.portfolio['positions'] * self.portfolio['last_price'])
                        self.portfolio['cash'] += proceeds
                        self.portfolio['positions'] = 0
                        print(f"执行卖出: 收入 ${proceeds:.2f}，盈亏 ${profit:.2f}")
                    
                    # 显示当前组合状态
                    total_value = self.portfolio['cash'] + self.portfolio['positions'] * price
                    print(f"组合价值: ${total_value:.2f}")
                
                time.sleep(60)  # 等待1分钟
                
            except Exception as e:
                print(f"模拟交易出错: {e}")
                time.sleep(30)
        
        print("\n模拟交易结束")

def main():
    """主函数演示完整流程"""
    print("=== 加密货币交易预测系统 ===\n")
    
    # 代理配置示例（请根据实际情况修改）
    # 方式1: 字符串格式
    # proxy = "http://127.0.0.1:7890"
    
    # 方式2: 字典格式
    proxy = {
        'http': 'http://127.0.0.1:20171',
        'https': 'http://127.0.0.1:20171'
    }
    
    # 方式3: socks代理
    # proxy = {
    #     'http': 'socks5://127.0.0.1:1080',
    #     'https': 'socks5://127.0.0.1:1080'
    # }
    
    # 不使用代理
    # proxy = None
    
    # 时间范围配置（可根据需要修改）
    # 方式1: 最近N天的数据
    days_back = 180  # 获取最近90天数据
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days_back)
    
    # 方式2: 指定具体时间范围
    symbol = "BTCUSDT"
    interval = "1m"
    # start_time = "2025-01-01"
    # end_time = "2025-08-04"
    
    # 方式3: 使用默认（最近1000条数据）
    # start_time = None
    # end_time = None
    
    print(f"配置信息:")
    print(f"  交易对: {symbol}")
    print(f"  时间间隔: {interval}")
    print(f"  时间范围: {start_time.strftime('%Y-%m-%d')} 到 {end_time.strftime('%Y-%m-%d')}")
    print(f"  预计数据量: {days_back * 24} 条 (按小时计算)\n")
    
    # 1. 初始化数据采集器
    print("1. 正在初始化数据采集器...")
    collector = BinanceDataCollector(proxy=proxy, timeout=15)
    
    # 显示本地数据文件
    print("\n本地数据文件状态:")
    collector.list_local_data()
    

    
    # 测试连接
    if not collector.test_connection():
        print("API连接失败，尝试使用本地数据...")
        df = collector.load_data(symbol, interval, start_time, end_time)
        if df is None:
            print("没有可用的本地数据，程序退出")
            return
    else:
        # 获取服务器时间
        server_time = collector.get_server_time()
        if server_time:
            print(f"服务器时间: {server_time}")
        
        # 获取或更新数据
        print(f"\n2. 正在获取数据...")
        force_update = False  # 设置为True强制重新下载
        df = collector.get_or_update_data(
            symbol=symbol, 
            interval=interval, 
            start_time=start_time, 
            end_time=end_time,
            force_update=force_update
        )
    
    
    if df is None:
        print("数据获取失败，程序退出")
        return
    
    print(f"\n数据统计:")
    print(f"  数据量: {len(df)} 条")
    print(f"  时间范围: {df.index[0]} 到 {df.index[-1]}")
    print(f"  价格范围: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"  数据完整性: {(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%")
    
    # 3. 模型训练
    print("3. 正在训练模型...")
    model = TradingModel()
    train_results = model.train_model(df)
    print()
    
    # 4. 回测
    print("4. 正在运行回测...")
    backtest = BacktestEngine(initial_capital=10000)
    
    # 获取预测结果用于回测
    predictions, _ = model.predict(df)
    backtest_results = backtest.run_backtest(df, predictions)
    
    print(f"回测结果:")
    print(f"初始资金: ${backtest.initial_capital:.2f}")
    print(f"最终价值: ${backtest_results['final_value']:.2f}")
    print(f"总收益率: {backtest_results['total_return']:.2%}")
    print(f"交易次数: {len(backtest_results['trades'])}")
    
    # 绘制回测结果
    # 绘制回测结果
    buy_hold_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * backtest.initial_capital + backtest.initial_capital
    benchmark_returns = np.linspace(backtest.initial_capital, buy_hold_return, len(df))
    
    backtest.plot_results(df, benchmark_returns)
    
    # 5. 实盘模拟演示
    print("\n5. 实盘模拟演示（获取当前预测）...")
    simulator = LiveTradingSimulator(model, collector)
    current_prediction = simulator.get_current_prediction()
    
    if current_prediction:
        print(f"当前时间: {current_prediction['timestamp']}")
        print(f"当前价格: ${current_prediction['price']:.2f}")
        prediction_labels = ['下跌', '横盘', '上涨']
        print(f"预测结果: {prediction_labels[current_prediction['prediction']]}")
        
        probs = current_prediction['probabilities']
        print("预测概率:")
        for label, prob in probs.items():
            print(f"  {label}: {prob:.3f}")
    
    # 6. 数据管理
    print(f"\n6. 数据管理...")
    print("可用操作:")
    print("  - 查看所有本地数据: collector.list_local_data()")
    print("  - 清理30天前的数据: collector.clean_old_data(30)")
    print("  - 强制更新数据: collector.get_or_update_data(..., force_update=True)")
    
    print("\n=== 系统演示完成 ===")
    
    # 保存模型
    print("\n7. 保存模型...")
    model_info = {
        'model': model.model,
        'scaler': model.scaler,
        'feature_columns': model.feature_columns,
        'training_data_info': {
            'symbol': symbol,
            'interval': interval,
            'start_time': start_time.strftime('%Y-%m-%d'),
            'end_time': end_time.strftime('%Y-%m-%d'),
            'data_length': len(df),
            'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    }
    
    joblib.dump(model_info, 'trading_model.pkl')
    print("模型已保存为 trading_model.pkl")
    
    # 返回关键对象供进一步使用
    return {
        'collector': collector,
        'model': model,
        'backtest': backtest,
        'data': df,
        'results': backtest_results
    }


def load_model(model_path='trading_model.pkl'):
    """加载已保存的模型"""
    try:
        model_info = joblib.load(model_path)
        print(f"成功加载模型: {model_path}")
        
        if 'training_data_info' in model_info:
            info = model_info['training_data_info']
            print(f"模型训练信息:")
            print(f"  交易对: {info.get('symbol', 'Unknown')}")
            print(f"  时间间隔: {info.get('interval', 'Unknown')}")
            print(f"  训练数据范围: {info.get('start_time', 'Unknown')} 到 {info.get('end_time', 'Unknown')}")
            print(f"  数据量: {info.get('data_length', 'Unknown')} 条")
            print(f"  训练时间: {info.get('training_time', 'Unknown')}")
        
        return model_info
    except Exception as e:
        print(f"加载模型失败: {e}")
        return None


def quick_prediction(symbol="BTCUSDT", interval="1h", model_path='trading_model.pkl', proxy=None):
    """快速预测函数"""
    print(f"=== 快速预测 {symbol} ===")
    
    # 加载模型
    model_info = load_model(model_path)
    if model_info is None:
        print("请先训练模型")
        return None
    
    # 初始化数据采集器
    collector = BinanceDataCollector(proxy=proxy)
    
    # 获取最新数据
    df = collector.get_klines(symbol=symbol, interval=interval, limit=100)
    if df is None:
        print("获取数据失败")
        return None
    
    # 重建模型对象
    model = TradingModel()
    model.model = model_info['model']
    model.scaler = model_info['scaler']
    model.feature_columns = model_info['feature_columns']
    model.is_trained = True
    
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
        'prediction_label': prediction_labels[latest_prediction]
    }


def batch_download_data(symbols=None, intervals=None, days_back=90, proxy=None):
    """批量下载多个交易对的数据"""
    if symbols is None:
        symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "SOLUSDT"]
    
    if intervals is None:
        intervals = ["1h"]
    
    print(f"=== 批量下载数据 ===")
    print(f"交易对: {symbols}")
    print(f"时间间隔: {intervals}")
    print(f"时间范围: 最近 {days_back} 天\n")
    
    collector = BinanceDataCollector(proxy=proxy)
    
    # 测试连接
    if not collector.test_connection():
        print("API连接失败")
        return
    
    results = {}
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days_back)
    
    for symbol in symbols:
        results[symbol] = {}
        for interval in intervals:
            print(f"\n正在下载 {symbol} {interval} 数据...")
            
            try:
                df = collector.get_klines_batch(
                    symbol=symbol,
                    interval=interval,
                    start_time=start_time,
                    end_time=end_time
                )
                
                if df is not None:
                    # 保存数据
                    filepath = collector.save_data(df, symbol, interval, start_time, end_time)
                    results[symbol][interval] = {
                        'success': True,
                        'data_length': len(df),
                        'filepath': filepath,
                        'time_range': f"{df.index[0]} to {df.index[-1]}"
                    }
                    print(f"✓ {symbol} {interval}: {len(df)} 条数据")
                else:
                    results[symbol][interval] = {'success': False}
                    print(f"✗ {symbol} {interval}: 下载失败")
                
                # 避免请求过于频繁
                time.sleep(1)
                
            except Exception as e:
                print(f"✗ {symbol} {interval}: 错误 - {e}")
                results[symbol][interval] = {'success': False, 'error': str(e)}
    
    # 显示下载结果摘要
    print(f"\n=== 下载结果摘要 ===")
    total_success = 0
    total_attempts = 0
    
    for symbol in symbols:
        for interval in intervals:
            total_attempts += 1
            if results[symbol][interval].get('success', False):
                total_success += 1
                data_length = results[symbol][interval]['data_length']
                print(f"✓ {symbol} {interval}: {data_length} 条数据")
            else:
                print(f"✗ {symbol} {interval}: 失败")
    
    print(f"\n成功率: {total_success}/{total_attempts} ({total_success/total_attempts*100:.1f}%)")
    
    return results

if __name__ == "__main__":
    main()