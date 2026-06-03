"""
光伏故障检测模型训练系统 - 简化版
运行完整训练和评估流程
"""

import os
import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from main_train import main as train_main
from model_evaluation import ModelEvaluator
from data_utils import prepare_datasets, PROCESSED_DIR
from config import EPOCHS, BATCH_SIZE, LEARNING_RATE, OPTIMIZER, FOCAL_GAMMA, GRAD_CLIP_NORM, GRAD_CLIP_VALUE
4

def print_welcome():
    """打印欢迎信息"""
    print("\n" + "="*80)
    print("光伏故障检测模型训练系统 - 完整数据集训练")
    print("="*80)
    print("数据配置:")
    print(f"  - 完整数据集: 约1000万行数据")
    print(f"  - 划分比例: 7:1.5:1.5 (时间序列)")
    print(f"  - 故障类别: 0-5 (正常、短路、劣化、开路、部分阴影、完全阴影)")
    print("\n训练配置:")
    print(f"  - Epochs: {EPOCHS}轮")
    print(f"  - Batch Size: {BATCH_SIZE}")
    print(f"  - 学习率: {LEARNING_RATE}")
    print(f"  - 优化器: {OPTIMIZER.upper()}")
    print(f"  - Focal Loss gamma: {FOCAL_GAMMA}")
    print(f"  - 梯度裁剪阈值: {GRAD_CLIP_NORM}")
    print(f"  - 学习率调度器: 余弦退火 + 热身")
    print(f"  - 处理数据不平衡: 类别权重 + Focal Loss (gamma={FOCAL_GAMMA})")
    print(f"  - 梯度裁剪: 范数裁剪({GRAD_CLIP_NORM}) + 值裁剪({GRAD_CLIP_VALUE})")
    print(f"  - 保存每个epoch的权重")
    print(f"  - 保存最佳模型权重")
    print("\n训练流程:")
    print("  1. 准备数据集（生成CSV文件）")
    print("  2. 训练四种模型")
    print("  3. 保存每个epoch的检查点")
    print("  4. 保存最佳模型权重")
    print("  5. 生成训练曲线和评估可视化")
    print("\n训练模型:")
    print("  1. CNN - 卷积神经网络 (Conv1d)")
    print("  2. CNN+LSTM - 卷积 + 双向LSTM")
    print("  3. CNN+LSTM+XGBoost - 卷积+LSTM特征 + XGBoost分类")
    print("  4. CNN+LSTM+Attention+XGBoost - 卷积+LSTM+注意力 + XGBoost分类")
    print("\n输出目录:")
    print(f"  - 检查点: outputs/checkpoints/")
    print(f"  - 最佳模型: outputs/models/")
    print(f"  - 训练日志: outputs/logs/")
    print(f"  - 可视化: outputs/visualizations/")
    print("="*80)


def prepare_data():
    """准备数据集（检查并生成CSV文件）"""
    print("\n检查数据集...")

    train_path = PROCESSED_DIR / "train.csv"
    val_path = PROCESSED_DIR / "val.csv"
    test_path = PROCESSED_DIR / "test.csv"

    if train_path.exists() and val_path.exists() and test_path.exists():
        print(f"[OK] CSV文件已存在:")
        print(f"  训练集: {train_path}")
        print(f"  验证集: {val_path}")
        print(f"  测试集: {test_path}")
        return True
    else:
        print("CSV文件不存在，准备生成数据集...")
        try:
            prepare_datasets()
            print("[OK] 数据集准备完成")
            return True
        except Exception as e:
            print(f"[ERROR] 数据集准备失败: {e}")
            return False


def run_training():
    """运行训练"""
    print("\n开始训练...")

    # 先准备数据
    if not prepare_data():
        print("训练终止: 数据准备失败")
        return False

    try:
        train_main()
        return True
    except Exception as e:
        print(f"训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_evaluation():
    """运行评估"""
    print("\n运行模型评估...")
    try:
        evaluator = ModelEvaluator()
        evaluator.evaluate_all_models()
        evaluator.print_comparison_table()

        # 生成详细报告
        report_path = evaluator.generate_comparison_report()
        print(f"\n详细报告已保存到: {report_path}")

        # 生成可视化图表
        print("\n生成可视化图表...")
        evaluator.save_all_visualizations()
        print(f"[OK] 所有可视化图表已生成")

        return evaluator

    except Exception as e:
        print(f"评估失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_full_pipeline():
    """运行完整流程：训练 + 评估"""
    print_welcome()
    print("\n运行完整训练和评估流程...")
    print("="*80)

    # 运行训练
    if not run_training():
        print("\n训练失败，终止流程")
        return False

    # 运行评估
    evaluator = run_evaluation()

    if evaluator:
        print("\n" + "="*80)
        print("训练和评估完成!")
        print("="*80)

        # 提示用户如何查看结果
        results_file = Path("outputs/results_all.json")
        if results_file.exists():
            print(f"\n结果文件位置: {results_file}")
            print("包含以下内容:")
            print("  - 四个模型的性能指标")
            print("  - 训练时间")
            print("  - 混淆矩阵")
            print("  - 类别分布")

        # 提示最佳权重位置
        models_dir = Path("outputs/models")
        if models_dir.exists():
            best_models = list(models_dir.glob("*_best.pt"))
            if best_models:
                print(f"\n最佳模型权重位置: {models_dir}/")
                print("包含以下最佳模型:")
                for model_path in best_models:
                    print(f"  - {model_path.name}")
    else:
        print("\n评估失败，请检查错误信息")
        return False

    return True


def plot_existing_logs():
    """绘制现有日志的训练曲线"""
    print("\n绘制现有训练日志曲线...")

    logs_dir = Path("outputs/logs")
    if not logs_dir.exists():
        print(f"日志目录不存在: {logs_dir}")
        return

    # 查找所有训练日志
    log_files = list(logs_dir.glob("**/training_log.csv"))
    if not log_files:
        print("未找到训练日志文件")
        return

    print(f"找到 {len(log_files)} 个训练日志文件")

    # 导入绘图库
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np

    for log_file in log_files:
        try:
            # 读取日志
            df = pd.read_csv(log_file)
            if len(df) < 2:
                print(f"日志文件数据不足: {log_file}")
                continue

            model_name = log_file.parent.name

            # 创建图表
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            fig.suptitle(f'{model_name} 训练曲线', fontsize=14)

            # 损失曲线
            epochs = df['epoch']
            ax1.plot(epochs, df['train_loss'], 'b-', label='训练损失', linewidth=2)
            ax1.plot(epochs, df['val_loss'], 'r-', label='验证损失', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('损失')
            ax1.set_title('损失曲线')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(bottom=0)

            # 准确率曲线
            ax2.plot(epochs, df['val_acc'], 'g-', label='验证准确率', linewidth=2)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('准确率')
            ax2.set_title('准确率曲线')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim(0, 1)
            ax2.set_yticks([i/10 for i in range(11)])

            plt.tight_layout()

            # 保存图表
            output_dir = Path("outputs/visualizations/existing_logs")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{model_name}_training_curves.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"  [OK] {model_name}: 曲线已保存到 {output_path}")

        except Exception as e:
            print(f"  [ERROR] 处理 {log_file} 时出错: {e}")

    print("\n所有训练曲线已生成到 outputs/visualizations/existing_logs/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='光伏故障检测模型训练系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python run.py                    # 运行完整流程 (训练+评估)
  python run.py --plot-logs       # 仅绘制现有日志的训练曲线
        """
    )
    parser.add_argument('--plot-logs', action='store_true',
                       help='仅绘制现有日志的训练曲线，不进行训练')

    args = parser.parse_args()

    if args.plot_logs:
        plot_existing_logs()
    else:
        # 默认运行完整流程
        success = run_full_pipeline()
        if success:
            print("\n流程执行成功!")
        else:
            print("\n流程执行失败!")
            sys.exit(1)