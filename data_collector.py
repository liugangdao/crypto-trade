# -*- coding: utf-8 -*-
"""
数据采集模块
负责从Binance API获取数据并管理本地存储
"""

import pandas as pd
import numpy as np
import requests
import time
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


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
    # 示例用法
    proxy = {
        'http': 'http://127.0.0.1:20171',
        'https': 'http://127.0.0.1:20171'
    }
    
    collector = BinanceDataCollector(proxy=proxy)
    
    # 测试连接
    if collector.test_connection():
        # 获取数据
        df = collector.get_or_update_data("BTCUSDT", "1h")
        if df is not None:
            print(f"数据形状: {df.shape}")
            print(df.head())