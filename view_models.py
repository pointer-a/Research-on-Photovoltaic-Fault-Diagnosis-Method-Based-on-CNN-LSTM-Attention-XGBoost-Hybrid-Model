#!/usr/bin/env python3
"""
查看模型权重文件工具
此脚本用于查看 pv_modeling/outputs/models/ 目录下的二进制模型文件
包括 .pt (PyTorch) 和 .pkl (XGBoost) 文件
"""

import os
import sys
import torch
import joblib
import numpy as np
from pathlib import Path

def setup_environment():
    """检查并导入必要的模块"""
    try:
        import torch
        import joblib
        import numpy as np
        print("✓ 所有必要模块已安装")
        return True
    except ImportError as e:
        print(f"✗ 缺少模块: {e}")
        print("\n请安装依赖:")
        print("pip install torch numpy pandas scikit-learn xgboost joblib")
        return False

def check_files():
    """检查模型文件是否存在"""
    models_dir = Path("outputs/models")
    if not models_dir.exists():
        print(f"✗ 模型目录不存在: {models_dir.absolute()}")
        return []

    files = list(models_dir.glob("*.pt")) + list(models_dir.glob("*.pkl"))
    if not files:
        print(f"✗ 目录中没有找到 .pt 或 .pkl 文件: {models_dir.absolute()}")
        return []

    print(f"✓ 在 {models_dir.absolute()} 中找到 {len(files)} 个模型文件")
    return files

def view_pytorch_model(filepath):
    """查看PyTorch模型文件"""
    print(f"\n{'='*60}")
    print(f"查看PyTorch模型: {filepath.name}")
    print('='*60)

    try:
        # 加载模型（使用CPU）
        data = torch.load(filepath, map_location='cpu')

        # 检查是否是state_dict还是完整模型
        if isinstance(data, dict):
            print(f"文件类型: state_dict (参数字典)")
            print(f"参数数量: {len(data)}")
            print("\n参数详情:")
            for i, (key, value) in enumerate(data.items()):
                if hasattr(value, 'shape'):
                    print(f"  {i+1:2d}. {key:40s} {str(value.shape):20s} {value.dtype}")
                else:
                    print(f"  {i+1:2d}. {key:40s} {type(value).__name__}")

                # 只显示前5个参数
                if i >= 4 and len(data) > 5:
                    remaining = len(data) - 5
                    print(f"  ... 还有 {remaining} 个参数")
                    break
        else:
            print(f"文件类型: {type(data).__name__}")
            print(f"模型结构: {data}")

        # 计算总参数数量
        if isinstance(data, dict):
            total_params = 0
            for key, value in data.items():
                if hasattr(value, 'numel'):
                    total_params += value.numel()
            print(f"\n总参数量: {total_params:,}")

            # 显示文件大小
            file_size = os.path.getsize(filepath)
            print(f"文件大小: {file_size:,} 字节 ({file_size/1024/1024:.2f} MB)")

    except Exception as e:
        print(f"✗ 加载失败: {e}")

def view_xgboost_model(filepath):
    """查看XGBoost模型文件"""
    print(f"\n{'='*60}")
    print(f"查看XGBoost模型: {filepath.name}")
    print('='*60)

    try:
        # 加载模型
        model = joblib.load(filepath)

        print(f"模型类型: {type(model).__name__}")

        # 检查是否是XGBoost模型
        if hasattr(model, '__class__'):
            print(f"模型类: {model.__class__.__name__}")

        # 显示基本属性
        if hasattr(model, 'n_estimators'):
            print(f"树的数量 (n_estimators): {model.n_estimators}")
        if hasattr(model, 'max_depth'):
            print(f"最大深度 (max_depth): {model.max_depth}")
        if hasattr(model, 'learning_rate'):
            print(f"学习率 (learning_rate): {model.learning_rate}")
        if hasattr(model, 'n_features_in_'):
            print(f"输入特征数: {model.n_features_in_}")
        if hasattr(model, 'n_classes_'):
            print(f"类别数: {model.n_classes_}")

        # 显示文件大小
        file_size = os.path.getsize(filepath)
        print(f"文件大小: {file_size:,} 字节 ({file_size/1024/1024:.2f} MB)")

        # 如果是XGBoost分类器，显示更多信息
        if hasattr(model, 'get_booster'):
            print("\n模型详细信息:")
            booster = model.get_booster()
            try:
                # 尝试获取特征重要性
                importance = booster.get_score(importance_type='weight')
                if importance:
                    print(f"特征重要性类型: weight")
                    print(f"重要特征数量: {len(importance)}")
            except:
                pass

    except Exception as e:
        print(f"✗ 加载失败: {e}")

def main():
    """主函数"""
    print("模型文件查看工具")
    print("="*60)
    print("此工具用于查看二进制模型文件 (.pt, .pkl)")
    print("这些文件是机器学习模型权重，不是文本文件")
    print("="*60)

    # 检查环境
    if not setup_environment():
        return

    # 检查文件
    files = check_files()
    if not files:
        print("\n请确保在正确目录下运行此脚本:")
        print("cd d:\\统计建模数据\\pv_modeling")
        print("python view_models.py")
        return

    # 按类型分类
    pytorch_files = [f for f in files if f.suffix == '.pt']
    xgboost_files = [f for f in files if f.suffix == '.pkl']

    print(f"\n找到 {len(pytorch_files)} 个PyTorch模型 (.pt)")
    print(f"找到 {len(xgboost_files)} 个XGBoost模型 (.pkl)")

    # 查看所有文件
    for filepath in files:
        if filepath.suffix == '.pt':
            view_pytorch_model(filepath)
        elif filepath.suffix == '.pkl':
            view_xgboost_model(filepath)

    print(f"\n{'='*60}")
    print("使用说明:")
    print("1. 这些是二进制文件，不能在文本编辑器中直接查看")
    print("2. 使用此脚本或类似工具查看模型结构和参数")
    print("3. 要使用模型进行预测，请参考 run.py 和 main_train.py")
    print("="*60)

    # 提供进一步操作建议
    print("\n下一步操作建议:")
    print("1. 运行完整评估: python run.py --evaluate-only")
    print("2. 查看模型性能: 查看 outputs/results_all.json")
    print("3. 重新训练模型: python run.py --train")

if __name__ == "__main__":
    main()