#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复LSTM模型文件的脚本
处理编码问题导致的模型加载失败
"""

import os
import torch
import shutil
from datetime import datetime


def fix_lstm_models(model_dir="lstm_models", backup_dir="lstm_models_backup"):
    """修复LSTM模型文件"""
    
    if not os.path.exists(model_dir):
        print(f"模型目录不存在: {model_dir}")
        return
    
    # 创建备份目录
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)
        print(f"创建备份目录: {backup_dir}")
    
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
    
    if not model_files:
        print("没有找到LSTM模型文件")
        return
    
    print(f"找到 {len(model_files)} 个模型文件")
    
    fixed_count = 0
    failed_count = 0
    
    for model_file in model_files:
        model_path = os.path.join(model_dir, model_file)
        backup_path = os.path.join(backup_dir, model_file)
        
        print(f"\n处理模型: {model_file}")
        
        try:
            # 备份原文件
            shutil.copy2(model_path, backup_path)
            print(f"  已备份到: {backup_path}")
            
            # 尝试加载模型
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                print("  ✓ 模型文件正常，无需修复")
                continue
            except Exception as load_error:
                print(f"  ✗ 加载失败: {load_error}")
                
                # 尝试不同的编码方式加载
                checkpoint = None
                for encoding in ['utf-8', 'latin-1', None]:
                    try:
                        if encoding:
                            checkpoint = torch.load(model_path, map_location='cpu', encoding=encoding)
                        else:
                            checkpoint = torch.load(model_path, map_location='cpu')
                        print(f"  ✓ 使用编码 {encoding or 'default'} 成功加载")
                        break
                    except Exception as e:
                        print(f"  ✗ 编码 {encoding or 'default'} 失败: {e}")
                        continue
                
                if checkpoint is None:
                    print(f"  ✗ 无法修复模型: {model_file}")
                    failed_count += 1
                    continue
            
            # 重新保存模型，使用正确的格式
            fixed_checkpoint = {
                'model_state_dict': checkpoint['model_state_dict'],
                'model_config': {
                    'input_size': int(checkpoint['model_config']['input_size']),
                    'hidden_size': int(checkpoint['model_config']['hidden_size']),
                    'num_layers': int(checkpoint['model_config']['num_layers']),
                    'num_classes': int(checkpoint['model_config']['num_classes']),
                    'dropout': float(checkpoint['model_config'].get('dropout', 0.2))
                }
            }
            
            # 保存修复后的模型
            torch.save(fixed_checkpoint, model_path, pickle_protocol=2)
            print(f"  ✓ 模型已修复并重新保存")
            fixed_count += 1
            
        except Exception as e:
            print(f"  ✗ 修复失败: {e}")
            failed_count += 1
    
    print(f"\n修复完成:")
    print(f"  成功修复: {fixed_count} 个")
    print(f"  修复失败: {failed_count} 个")
    print(f"  备份位置: {backup_dir}")
    
    if failed_count > 0:
        print(f"\n建议删除无法修复的模型文件，重新训练")


def clean_corrupted_models(model_dir="lstm_models"):
    """清理损坏的模型文件"""
    
    if not os.path.exists(model_dir):
        print(f"模型目录不存在: {model_dir}")
        return
    
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
    
    if not model_files:
        print("没有找到LSTM模型文件")
        return
    
    corrupted_files = []
    
    for model_file in model_files:
        model_path = os.path.join(model_dir, model_file)
        
        try:
            # 尝试加载模型
            checkpoint = torch.load(model_path, map_location='cpu')
            print(f"✓ {model_file} - 正常")
        except Exception as e:
            print(f"✗ {model_file} - 损坏: {e}")
            corrupted_files.append(model_file)
    
    if corrupted_files:
        print(f"\n发现 {len(corrupted_files)} 个损坏的模型文件:")
        for file in corrupted_files:
            print(f"  - {file}")
        
        choice = input("\n是否删除这些损坏的文件? (y/n): ").strip().lower()
        if choice == 'y':
            for file in corrupted_files:
                model_path = os.path.join(model_dir, file)
                info_path = os.path.join(model_dir, file.replace('.pth', '_info.pkl'))
                
                # 删除模型文件
                if os.path.exists(model_path):
                    os.remove(model_path)
                    print(f"已删除: {model_path}")
                
                # 删除对应的信息文件
                if os.path.exists(info_path):
                    os.remove(info_path)
                    print(f"已删除: {info_path}")
            
            print("清理完成")
        else:
            print("已取消删除操作")
    else:
        print("所有模型文件都正常")


def main():
    """主函数"""
    print("=== LSTM模型修复工具 ===")
    print()
    print("选择操作:")
    print("1. 修复损坏的模型文件")
    print("2. 清理损坏的模型文件")
    print("3. 检查模型文件状态")
    print("0. 退出")
    
    choice = input("\n请选择 (0-3): ").strip()
    
    if choice == "1":
        fix_lstm_models()
    elif choice == "2":
        clean_corrupted_models()
    elif choice == "3":
        from lstm_trading_model import LSTMTradingModel
        lstm_model = LSTMTradingModel()
        lstm_model.list_models()
    elif choice == "0":
        print("退出")
    else:
        print("无效选择")


if __name__ == "__main__":
    main()