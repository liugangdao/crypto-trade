# -*- coding: utf-8 -*-
"""
技术指标计算模块
负责计算各种技术分析指标
"""

import pandas as pd
import numpy as np
import talib
import warnings
warnings.filterwarnings('ignore')


class TechnicalIndicators:
    """技术指标计算器"""
    
    @staticmethod
    def calculate_indicators(df):
        """
        计算技术指标 - 扩展版本，包含100+个特征
        
        参数:
        df: 包含OHLCV数据的DataFrame
        """
        df = df.copy()
        
        # ===== 1. 多周期移动平均线 =====
        sma_periods = [5, 10, 15, 20, 30, 50, 100, 200]
        for period in sma_periods:
            df[f'sma_{period}'] = talib.SMA(df['close'], timeperiod=period)
        
        ema_periods = [5, 10, 12, 15, 20, 26, 30, 50, 100]
        for period in ema_periods:
            df[f'ema_{period}'] = talib.EMA(df['close'], timeperiod=period)
        
        # WMA加权移动平均
        wma_periods = [10, 20, 30]
        for period in wma_periods:
            df[f'wma_{period}'] = talib.WMA(df['close'], timeperiod=period)
        
        # ===== 2. 趋势指标 =====
        # MACD系列
        df['macd'], df['macd_signal'], df['macd_hist'] = talib.MACD(df['close'])
        df['macd_fast'], df['macd_slow'], df['macd_hist_fast'] = talib.MACD(df['close'], fastperiod=5, slowperiod=10)
        
        # ADX系列
        df['adx'] = talib.ADX(df['high'], df['low'], df['close'], timeperiod=14)
        df['adx_21'] = talib.ADX(df['high'], df['low'], df['close'], timeperiod=21)
        df['plus_di'] = talib.PLUS_DI(df['high'], df['low'], df['close'], timeperiod=14)
        df['minus_di'] = talib.MINUS_DI(df['high'], df['low'], df['close'], timeperiod=14)
        df['plus_dm'] = talib.PLUS_DM(df['high'], df['low'], timeperiod=14)
        df['minus_dm'] = talib.MINUS_DM(df['high'], df['low'], timeperiod=14)
        
        # Aroon指标
        df['aroon_up'], df['aroon_down'] = talib.AROON(df['high'], df['low'], timeperiod=14)
        df['aroon_osc'] = talib.AROONOSC(df['high'], df['low'], timeperiod=14)
        
        # Parabolic SAR
        df['sar'] = talib.SAR(df['high'], df['low'])
        
        # ===== 3. 动量振荡器 =====
        # RSI系列
        rsi_periods = [6, 9, 14, 21, 30]
        for period in rsi_periods:
            df[f'rsi_{period}'] = talib.RSI(df['close'], timeperiod=period)
        
        # 随机指标系列
        df['slowk'], df['slowd'] = talib.STOCH(df['high'], df['low'], df['close'])
        df['fastk'], df['fastd'] = talib.STOCHF(df['high'], df['low'], df['close'])
        
        # STOCHRSI返回两个值，我们只取第一个
        stoch_rsi_k, stoch_rsi_d = talib.STOCHRSI(df['close'], timeperiod=14)
        df['stoch_rsi_k'] = stoch_rsi_k
        df['stoch_rsi_d'] = stoch_rsi_d
        
        # Williams %R
        willr_periods = [14, 21]
        for period in willr_periods:
            df[f'willr_{period}'] = talib.WILLR(df['high'], df['low'], df['close'], timeperiod=period)
        
        # CCI系列
        cci_periods = [14, 20]
        for period in cci_periods:
            df[f'cci_{period}'] = talib.CCI(df['high'], df['low'], df['close'], timeperiod=period)
        
        # ROC变化率
        roc_periods = [5, 10, 20]
        for period in roc_periods:
            df[f'roc_{period}'] = talib.ROC(df['close'], timeperiod=period)
        
        # Momentum
        mom_periods = [5, 10, 20]
        for period in mom_periods:
            df[f'mom_{period}'] = talib.MOM(df['close'], timeperiod=period)
        
        # ===== 4. 波动率指标 =====
        # 布林带系列
        bb_periods = [10, 20, 30]
        for period in bb_periods:
            upper, middle, lower = talib.BBANDS(df['close'], timeperiod=period)
            df[f'bb_upper_{period}'] = upper
            df[f'bb_middle_{period}'] = middle
            df[f'bb_lower_{period}'] = lower
            df[f'bb_width_{period}'] = (upper - lower) / middle
            df[f'bb_position_{period}'] = (df['close'] - lower) / (upper - lower)
        
        # ATR真实波动幅度
        atr_periods = [7, 14, 21]
        for period in atr_periods:
            df[f'atr_{period}'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=period)
        
        # Keltner通道 (确保依赖的指标已计算)
        if 'ema_20' in df.columns and 'atr_14' in df.columns:
            df['kc_upper'] = df['ema_20'] + 2 * df['atr_14']
            df['kc_lower'] = df['ema_20'] - 2 * df['atr_14']
            df['kc_position'] = (df['close'] - df['kc_lower']) / (df['kc_upper'] - df['kc_lower'])
        else:
            # 如果依赖指标不存在，使用EMA20和ATR14的默认计算
            ema_20_temp = talib.EMA(df['close'], timeperiod=20)
            atr_14_temp = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
            df['kc_upper'] = ema_20_temp + 2 * atr_14_temp
            df['kc_lower'] = ema_20_temp - 2 * atr_14_temp
            df['kc_position'] = (df['close'] - df['kc_lower']) / (df['kc_upper'] - df['kc_lower'])
        
        # ===== 5. 成交量指标 =====
        # 成交量移动平均
        vol_periods = [5, 10, 20, 50]
        for period in vol_periods:
            df[f'volume_sma_{period}'] = talib.SMA(df['volume'], timeperiod=period)
        
        # 成交量相关指标
        df['ad'] = talib.AD(df['high'], df['low'], df['close'], df['volume'])  # 累积/派发线
        df['adosc'] = talib.ADOSC(df['high'], df['low'], df['close'], df['volume'])  # A/D振荡器
        df['obv'] = talib.OBV(df['close'], df['volume'])  # 能量潮
        
        # 成交量价格趋势
        df['vpt'] = ((df['close'] - df['close'].shift(1)) / df['close'].shift(1) * df['volume']).cumsum()
        
        # 成交量比率
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']
        df['volume_change'] = df['volume'].pct_change()
        
        # ===== 6. 价格模式特征 =====
        # 价格变化率
        price_change_periods = [1, 2, 3, 5, 10, 20]
        for period in price_change_periods:
            df[f'price_change_{period}'] = df['close'].pct_change(periods=period)
        
        # 价格比率
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        df['high_close_ratio'] = df['high'] / df['close']
        df['low_close_ratio'] = df['low'] / df['close']
        
        # 价格位置
        df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        df['close_position_in_range'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        
        # 影线长度
        df['upper_shadow'] = (df['high'] - np.maximum(df['open'], df['close'])) / df['close']
        df['lower_shadow'] = (np.minimum(df['open'], df['close']) - df['low']) / df['close']
        df['body_size'] = abs(df['close'] - df['open']) / df['close']
        
        # ===== 7. 波动率特征 =====
        volatility_periods = [5, 10, 20, 30]
        for period in volatility_periods:
            df[f'volatility_{period}'] = df['close'].pct_change().rolling(window=period).std()
            df[f'volatility_high_low_{period}'] = ((df['high'] - df['low']) / df['close']).rolling(window=period).mean()
        
        # Garman-Klass波动率
        df['gk_volatility'] = np.sqrt(
            0.5 * (np.log(df['high'] / df['low'])) ** 2 - 
            (2 * np.log(2) - 1) * (np.log(df['close'] / df['open'])) ** 2
        )
        
        # ===== 8. 统计特征 =====
        # 滚动统计
        stat_periods = [10, 20, 50]
        for period in stat_periods:
            df[f'close_mean_{period}'] = df['close'].rolling(window=period).mean()
            df[f'close_std_{period}'] = df['close'].rolling(window=period).std()
            df[f'close_skew_{period}'] = df['close'].rolling(window=period).skew()
            df[f'close_kurt_{period}'] = df['close'].rolling(window=period).kurt()
            df[f'volume_mean_{period}'] = df['volume'].rolling(window=period).mean()
            df[f'volume_std_{period}'] = df['volume'].rolling(window=period).std()
        
        # Z-Score
        for period in [20, 50]:
            mean = df['close'].rolling(window=period).mean()
            std = df['close'].rolling(window=period).std()
            df[f'zscore_{period}'] = (df['close'] - mean) / std
        
        # ===== 9. 相对强度特征 =====
        # 相对于移动平均的位置
        for period in [10, 20, 50]:
            df[f'close_vs_sma_{period}'] = df['close'] / df[f'sma_{period}'] - 1
            df[f'close_vs_ema_{period}'] = df['close'] / df[f'ema_{period}'] - 1
        
        # 移动平均线之间的关系
        df['sma_5_vs_20'] = df['sma_5'] / df['sma_20'] - 1
        df['sma_10_vs_50'] = df['sma_10'] / df['sma_50'] - 1
        df['ema_12_vs_26'] = df['ema_12'] / df['ema_26'] - 1
        
        # ===== 10. 时间特征 =====
        if df.index.dtype.name.startswith('datetime'):
            df['hour'] = df.index.hour
            df['day_of_week'] = df.index.dayofweek
            df['day_of_month'] = df.index.day
            df['month'] = df.index.month
            
            # 周期性特征
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # ===== 11. 高级技术指标 =====
        # Ichimoku云图
        high_9 = df['high'].rolling(window=9).max()
        low_9 = df['low'].rolling(window=9).min()
        df['tenkan_sen'] = (high_9 + low_9) / 2
        
        high_26 = df['high'].rolling(window=26).max()
        low_26 = df['low'].rolling(window=26).min()
        df['kijun_sen'] = (high_26 + low_26) / 2
        
        df['senkou_span_a'] = ((df['tenkan_sen'] + df['kijun_sen']) / 2).shift(26)
        
        high_52 = df['high'].rolling(window=52).max()
        low_52 = df['low'].rolling(window=52).min()
        df['senkou_span_b'] = ((high_52 + low_52) / 2).shift(26)
        
        # Donchian通道
        for period in [10, 20]:
            df[f'donchian_high_{period}'] = df['high'].rolling(window=period).max()
            df[f'donchian_low_{period}'] = df['low'].rolling(window=period).min()
            df[f'donchian_mid_{period}'] = (df[f'donchian_high_{period}'] + df[f'donchian_low_{period}']) / 2
        
        # ===== 12. 市场结构特征 =====
        # 支撑阻力水平
        df['pivot'] = (df['high'] + df['low'] + df['close']) / 3
        df['r1'] = 2 * df['pivot'] - df['low']
        df['s1'] = 2 * df['pivot'] - df['high']
        df['r2'] = df['pivot'] + (df['high'] - df['low'])
        df['s2'] = df['pivot'] - (df['high'] - df['low'])
        
        # 价格相对于支撑阻力的位置
        df['close_vs_pivot'] = df['close'] / df['pivot'] - 1
        df['close_vs_r1'] = df['close'] / df['r1'] - 1
        df['close_vs_s1'] = df['close'] / df['s1'] - 1
        
        print(f"计算完成，总特征数: {len([col for col in df.columns if col not in ['open', 'high', 'low', 'close', 'volume']])}")
        
        return df
    
    @staticmethod
    def calculate_custom_indicators(df, config=None):
        """
        计算自定义技术指标
        
        参数:
        df: 包含OHLCV数据的DataFrame
        config: 自定义配置字典
        """
        if config is None:
            config = {}
        
        df = df.copy()
        
        # 可配置的移动平均线
        sma_periods = config.get('sma_periods', [5, 10, 20, 50])
        for period in sma_periods:
            df[f'sma_{period}'] = talib.SMA(df['close'], timeperiod=period)
        
        ema_periods = config.get('ema_periods', [5, 10, 20, 50])
        for period in ema_periods:
            df[f'ema_{period}'] = talib.EMA(df['close'], timeperiod=period)
        
        # 可配置的RSI
        rsi_periods = config.get('rsi_periods', [14])
        for period in rsi_periods:
            df[f'rsi_{period}'] = talib.RSI(df['close'], timeperiod=period)
        
        # 可配置的布林带
        bb_periods = config.get('bb_periods', [20])
        bb_stds = config.get('bb_stds', [2])
        for period in bb_periods:
            for std in bb_stds:
                upper, middle, lower = talib.BBANDS(df['close'], timeperiod=period, nbdevup=std, nbdevdn=std)
                df[f'bb_upper_{period}_{std}'] = upper
                df[f'bb_middle_{period}_{std}'] = middle
                df[f'bb_lower_{period}_{std}'] = lower
        
        return df
    
    @staticmethod
    def get_feature_columns():
        """获取扩展特征列名 - 100+个特征"""
        feature_columns = []
        
        # 1. 移动平均线
        sma_periods = [5, 10, 15, 20, 30, 50, 100, 200]
        feature_columns.extend([f'sma_{p}' for p in sma_periods])
        
        ema_periods = [5, 10, 12, 15, 20, 26, 30, 50, 100]
        feature_columns.extend([f'ema_{p}' for p in ema_periods])
        
        wma_periods = [10, 20, 30]
        feature_columns.extend([f'wma_{p}' for p in wma_periods])
        
        # 2. 趋势指标
        feature_columns.extend([
            'macd', 'macd_signal', 'macd_hist', 'macd_fast', 'macd_slow', 'macd_hist_fast',
            'adx', 'adx_21', 'plus_di', 'minus_di', 'plus_dm', 'minus_dm',
            'aroon_up', 'aroon_down', 'aroon_osc', 'sar'
        ])
        
        # 3. 动量振荡器
        rsi_periods = [6, 9, 14, 21, 30]
        feature_columns.extend([f'rsi_{p}' for p in rsi_periods])
        
        feature_columns.extend(['slowk', 'slowd', 'fastk', 'fastd', 'stoch_rsi_k', 'stoch_rsi_d'])
        
        willr_periods = [14, 21]
        feature_columns.extend([f'willr_{p}' for p in willr_periods])
        
        cci_periods = [14, 20]
        feature_columns.extend([f'cci_{p}' for p in cci_periods])
        
        roc_periods = [5, 10, 20]
        feature_columns.extend([f'roc_{p}' for p in roc_periods])
        
        mom_periods = [5, 10, 20]
        feature_columns.extend([f'mom_{p}' for p in mom_periods])
        
        # 4. 波动率指标
        bb_periods = [10, 20, 30]
        for p in bb_periods:
            feature_columns.extend([
                f'bb_upper_{p}', f'bb_middle_{p}', f'bb_lower_{p}',
                f'bb_width_{p}', f'bb_position_{p}'
            ])
        
        atr_periods = [7, 14, 21]
        feature_columns.extend([f'atr_{p}' for p in atr_periods])
        
        feature_columns.extend(['kc_upper', 'kc_lower', 'kc_position'])
        
        # 5. 成交量指标
        vol_periods = [5, 10, 20, 50]
        feature_columns.extend([f'volume_sma_{p}' for p in vol_periods])
        
        feature_columns.extend([
            'ad', 'adosc', 'obv', 'vpt', 'volume_ratio', 'volume_change'
        ])
        
        # 6. 价格模式特征
        price_change_periods = [1, 2, 3, 5, 10, 20]
        feature_columns.extend([f'price_change_{p}' for p in price_change_periods])
        
        feature_columns.extend([
            'high_low_ratio', 'close_open_ratio', 'high_close_ratio', 'low_close_ratio',
            'price_position', 'close_position_in_range', 'upper_shadow', 'lower_shadow', 'body_size'
        ])
        
        # 7. 波动率特征
        volatility_periods = [5, 10, 20, 30]
        for p in volatility_periods:
            feature_columns.extend([f'volatility_{p}', f'volatility_high_low_{p}'])
        
        feature_columns.append('gk_volatility')
        
        # 8. 统计特征
        stat_periods = [10, 20, 50]
        for p in stat_periods:
            feature_columns.extend([
                f'close_mean_{p}', f'close_std_{p}', f'close_skew_{p}', f'close_kurt_{p}',
                f'volume_mean_{p}', f'volume_std_{p}'
            ])
        
        feature_columns.extend(['zscore_20', 'zscore_50'])
        
        # 9. 相对强度特征
        for p in [10, 20, 50]:
            feature_columns.extend([f'close_vs_sma_{p}', f'close_vs_ema_{p}'])
        
        feature_columns.extend(['sma_5_vs_20', 'sma_10_vs_50', 'ema_12_vs_26'])
        
        # 10. 时间特征
        feature_columns.extend([
            'hour', 'day_of_week', 'day_of_month', 'month',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos'
        ])
        
        # 11. 高级技术指标
        feature_columns.extend([
            'tenkan_sen', 'kijun_sen', 'senkou_span_a', 'senkou_span_b'
        ])
        
        for p in [10, 20]:
            feature_columns.extend([f'donchian_high_{p}', f'donchian_low_{p}', f'donchian_mid_{p}'])
        
        # 12. 市场结构特征
        feature_columns.extend([
            'pivot', 'r1', 's1', 'r2', 's2',
            'close_vs_pivot', 'close_vs_r1', 'close_vs_s1'
        ])
        
        return feature_columns
    
    @staticmethod
    def analyze_feature_importance(df, target_column='future_return', top_n=20):
        """
        分析特征重要性
        
        参数:
        df: 包含特征和目标变量的DataFrame
        target_column: 目标变量列名
        top_n: 返回前N个重要特征
        """
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.feature_selection import mutual_info_regression
        import matplotlib.pyplot as plt
        
        # 获取特征列
        feature_cols = TechnicalIndicators.get_feature_columns()
        available_features = [col for col in feature_cols if col in df.columns]
        
        # 准备数据
        X = df[available_features].fillna(0)
        y = df[target_column].fillna(0)
        
        # 随机森林特征重要性
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)
        rf_importance = pd.DataFrame({
            'feature': available_features,
            'rf_importance': rf.feature_importances_
        }).sort_values('rf_importance', ascending=False)
        
        # 互信息特征重要性
        mi_scores = mutual_info_regression(X, y, random_state=42)
        mi_importance = pd.DataFrame({
            'feature': available_features,
            'mi_importance': mi_scores
        }).sort_values('mi_importance', ascending=False)
        
        # 合并结果
        importance_df = rf_importance.merge(mi_importance, on='feature')
        importance_df['combined_score'] = (
            importance_df['rf_importance'] * 0.6 + 
            importance_df['mi_importance'] * 0.4
        )
        importance_df = importance_df.sort_values('combined_score', ascending=False)
        
        print(f"特征重要性分析 (前{top_n}个):")
        print(importance_df.head(top_n).to_string(index=False))
        
        # 可视化
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(top_n)
        plt.barh(range(len(top_features)), top_features['combined_score'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('重要性得分')
        plt.title(f'前{top_n}个最重要特征')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df.head(top_n)
    
    @staticmethod
    def get_feature_groups():
        """获取特征分组，便于分析和选择"""
        return {
            'trend': [
                'sma_5', 'sma_10', 'sma_20', 'sma_50', 'ema_12', 'ema_26',
                'macd', 'macd_signal', 'adx', 'aroon_up', 'aroon_down'
            ],
            'momentum': [
                'rsi_14', 'rsi_21', 'slowk', 'slowd', 'willr_14', 'cci_14',
                'roc_10', 'mom_10', 'stoch_rsi'
            ],
            'volatility': [
                'bb_upper_20', 'bb_lower_20', 'bb_width_20', 'atr_14',
                'volatility_20', 'gk_volatility'
            ],
            'volume': [
                'volume_sma_20', 'ad', 'obv', 'volume_ratio', 'volume_change'
            ],
            'price_pattern': [
                'price_change_1', 'high_low_ratio', 'close_open_ratio',
                'upper_shadow', 'lower_shadow', 'body_size'
            ],
            'statistical': [
                'close_std_20', 'close_skew_20', 'zscore_20', 'close_vs_sma_20'
            ],
            'time': [
                'hour_sin', 'hour_cos', 'day_sin', 'day_cos'
            ]
        }
    
    @staticmethod
    def validate_data(df):
        """验证数据完整性"""
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"缺少必要的数据列: {missing_columns}")
        
        # 检查数据质量
        null_counts = df[required_columns].isnull().sum()
        if null_counts.sum() > 0:
            print(f"警告: 发现空值 - {null_counts.to_dict()}")
        
        # 检查价格数据的合理性
        if (df['high'] < df['low']).any():
            print("警告: 发现高价低于低价的异常数据")
        
        if (df['close'] > df['high']).any() or (df['close'] < df['low']).any():
            print("警告: 发现收盘价超出高低价范围的异常数据")
        
        return True


if __name__ == "__main__":
    # 示例用法
    from data_collector import BinanceDataCollector
    
    collector = BinanceDataCollector()
    df = collector.load_data("BTCUSDT", "1h")
    
    if df is not None:
        # 验证数据
        TechnicalIndicators.validate_data(df)
        
        # 计算指标
        df_with_indicators = TechnicalIndicators.calculate_indicators(df)
        print(f"原始数据列数: {len(df.columns)}")
        print(f"添加指标后列数: {len(df_with_indicators.columns)}")
        print(f"新增指标: {set(df_with_indicators.columns) - set(df.columns)}")