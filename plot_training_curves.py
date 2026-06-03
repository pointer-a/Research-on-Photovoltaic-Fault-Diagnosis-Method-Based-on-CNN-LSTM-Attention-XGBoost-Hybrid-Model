"""
训练曲线绘制脚本
读取现有的训练日志文件，绘制损失和准确率曲线
支持中文标签
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json
import sys


def setup_chinese_font():
    """设置中文字体"""
    try:
        import matplotlib
        font_options = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans', 'Arial Unicode MS']
        available_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')

        selected_font = None
        for font_name in font_options:
            if any(font_name.lower() in font_path.lower() for font_path in available_fonts):
                selected_font = font_name
                break

        if selected_font:
            plt.rcParams['font.sans-serif'] = [selected_font]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"使用中文字体: {selected_font}")
        else:
            print("警告: 未找到中文字体，使用默认字体")
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
    except Exception as e:
        print(f"字体设置错误: {e}")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False


def plot_single_model_log(log_file, output_dir):
    """绘制单个模型的训练曲线"""
    try:
        # 读取日志
        df = pd.read_csv(log_file)
        if len(df) < 2:
            print(f"  警告: 日志文件数据不足: {log_file}")
            return False

        model_name = log_file.parent.name
        print(f"  处理: {model_name}")

        # 创建图表
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f'{model_name} 训练曲线', fontsize=14)

        epochs = df['epoch']

        # 损失曲线
        axes[0].plot(epochs, df['train_loss'], 'b-', label='训练损失', linewidth=2)
        if 'val_loss' in df.columns:
            axes[0].plot(epochs, df['val_loss'], 'r-', label='验证损失', linewidth=2)
        axes[0].set_xlabel('训练轮次 (Epoch)')
        axes[0].set_ylabel('损失值')
        axes[0].set_title('损失曲线')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 准确率曲线
        if 'val_acc' in df.columns:
            axes[1].plot(epochs, df['val_acc'], 'g-', label='验证准确率', linewidth=2)
            axes[1].set_xlabel('训练轮次 (Epoch)')
            axes[1].set_ylabel('准确率')
            axes[1].set_title('准确率曲线')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, '无准确率数据',
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[1].transAxes)
            axes[1].set_title('无准确率数据')

        # 学习率曲线
        if 'learning_rate' in df.columns:
            axes[2].plot(epochs, df['learning_rate'], 'purple', label='学习率', linewidth=2)
            axes[2].set_xlabel('训练轮次 (Epoch)')
            axes[2].set_ylabel('学习率')
            axes[2].set_title('学习率曲线')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        else:
            axes[2].text(0.5, 0.5, '无学习率数据',
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[2].transAxes)
            axes[2].set_title('无学习率数据')

        plt.tight_layout()

        # 保存图表
        output_path = output_dir / f"{model_name}_training_curves.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        # 保存数据为JSON
        json_path = output_dir / f"{model_name}_training_data.json"
        data_dict = {
            'model_name': model_name,
            'epochs': epochs.tolist(),
            'train_loss': df['train_loss'].tolist() if 'train_loss' in df.columns else [],
            'val_loss': df['val_loss'].tolist() if 'val_loss' in df.columns else [],
            'val_acc': df['val_acc'].tolist() if 'val_acc' in df.columns else [],
            'learning_rate': df['learning_rate'].tolist() if 'learning_rate' in df.columns else []
        }
        json_path.write_text(json.dumps(data_dict, indent=2, ensure_ascii=False), encoding='utf-8')

        print(f"    [OK] 曲线图: {output_path}")
        print(f"    [OK] 数据文件: {json_path}")
        return True

    except Exception as e:
        print(f"    [ERROR] 处理 {log_file} 时出错: {e}")
        import traceback
        traceback.print_exc()
        return False


def plot_all_models_comparison(log_files, output_dir):
    """绘制所有模型的对比曲线"""
    if len(log_files) < 2:
        print("模型数量不足，跳过对比图")
        return

    try:
        print("\n生成模型对比图...")

        # 收集所有模型数据
        all_data = []
        model_names = []

        for log_file in log_files:
            try:
                df = pd.read_csv(log_file)
                if len(df) < 2:
                    continue

                model_name = log_file.parent.name
                model_names.append(model_name)

                data = {
                    'name': model_name,
                    'epochs': df['epoch'].values,
                    'train_loss': df['train_loss'].values if 'train_loss' in df.columns else None,
                    'val_loss': df['val_loss'].values if 'val_loss' in df.columns else None,
                    'val_acc': df['val_acc'].values if 'val_acc' in df.columns else None
                }
                all_data.append(data)
            except:
                continue

        if len(all_data) < 2:
            print("有效模型数据不足，跳过对比图")
            return

        # 创建对比图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('模型训练曲线对比', fontsize=16)

        colors = plt.cm.tab10(np.linspace(0, 1, len(all_data)))

        # 训练损失对比
        ax = axes[0, 0]
        for i, data in enumerate(all_data):
            if data['train_loss'] is not None:
                ax.plot(data['epochs'], data['train_loss'], color=colors[i], label=data['name'], linewidth=2)
        ax.set_xlabel('训练轮次 (Epoch)')
        ax.set_ylabel('训练损失')
        ax.set_title('训练损失对比')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 验证损失对比
        ax = axes[0, 1]
        for i, data in enumerate(all_data):
            if data['val_loss'] is not None:
                ax.plot(data['epochs'], data['val_loss'], color=colors[i], label=data['name'], linewidth=2)
        ax.set_xlabel('训练轮次 (Epoch)')
        ax.set_ylabel('验证损失')
        ax.set_title('验证损失对比')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 验证准确率对比
        ax = axes[1, 0]
        for i, data in enumerate(all_data):
            if data['val_acc'] is not None:
                ax.plot(data['epochs'], data['val_acc'], color=colors[i], label=data['name'], linewidth=2)
        ax.set_xlabel('训练轮次 (Epoch)')
        ax.set_ylabel('验证准确率')
        ax.set_title('验证准确率对比')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 最终性能对比
        ax = axes[1, 1]
        final_accuracies = []
        valid_names = []
        for data in all_data:
            if data['val_acc'] is not None and len(data['val_acc']) > 0:
                final_accuracies.append(data['val_acc'][-1])
                valid_names.append(data['name'])

        if final_accuracies:
            x_pos = np.arange(len(valid_names))
            bars = ax.bar(x_pos, final_accuracies, color=colors[:len(valid_names)])
            ax.set_xlabel('模型')
            ax.set_ylabel('最终验证准确率')
            ax.set_title('最终性能对比')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(valid_names, rotation=45, ha='right')
            ax.grid(True, alpha=0.3)

            # 在柱子上添加数值
            for bar, acc in zip(bars, final_accuracies):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{acc:.4f}', ha='center', va='bottom')
        else:
            ax.text(0.5, 0.5, '无准确率数据',
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes)
            ax.set_title('无准确率数据')

        plt.tight_layout()

        # 保存对比图
        output_path = output_dir / "models_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  [OK] 模型对比图: {output_path}")

    except Exception as e:
        print(f"  [ERROR] 生成对比图时出错: {e}")
        import traceback
        traceback.print_exc()


def plot_from_results_json():
    """从 results_all.json 读取四个模型的收敛历史并绘制曲线"""
    print("\n从 results_all.json 绘制四个模型曲线...")

    results_path = Path("outputs/results_all.json")
    if not results_path.exists():
        print(f"  错误: {results_path} 不存在，请先运行训练")
        return

    import json
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    models_data = data.get('models', {})
    if not models_data:
        print("  错误: results_all.json 中没有模型数据")
        return

    output_dir = Path("outputs/visualizations/training_curves_from_json")
    output_dir.mkdir(parents=True, exist_ok=True)

    n_models = len(models_data)
    if n_models == 0:
        print("  没有模型数据")
        return

    # 每个模型单独绘制一张图（损失+准确率）
    for model_name, model_info in models_data.items():
        convergence = model_info.get('convergence', {})
        if not convergence:
            print(f"  {model_name}: 无收敛历史数据，跳过")
            continue

        train_loss = convergence.get('train_loss', [])
        val_loss = convergence.get('val_loss', [])
        val_acc = convergence.get('val_acc', [])

        if not train_loss and not val_loss and not val_acc:
            print(f"  {model_name}: 曲线数据为空，跳过")
            continue

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'{model_name} - 训练曲线', fontsize=14)

        epochs = list(range(1, len(train_loss) + 1)) if train_loss else \
                 list(range(1, len(val_loss) + 1)) if val_loss else \
                 list(range(1, len(val_acc) + 1))

        # 损失曲线
        if train_loss:
            ax1.plot(epochs[:len(train_loss)], train_loss, 'b-', label='训练损失', linewidth=2)
        if val_loss:
            ax1.plot(epochs[:len(val_loss)], val_loss, 'r-', label='验证损失', linewidth=2)
        ax1.set_xlabel('训练轮次 (Epoch)')
        ax1.set_ylabel('损失值')
        ax1.set_title('损失曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 准确率曲线
        if val_acc:
            ax2.plot(epochs[:len(val_acc)], val_acc, 'g-', label='验证准确率', linewidth=2)
        ax2.set_xlabel('训练轮次 (Epoch)')
        ax2.set_ylabel('准确率')
        ax2.set_title('准确率曲线')
        if val_acc:
            ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = output_dir / f"{model_name}_curves.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        # 打印关键数据点
        print(f"\n  {model_name}:")
        if train_loss:
            print(f"    训练损失: {train_loss[0]:.4f} -> {train_loss[-1]:.4f} ({len(train_loss)} epochs)")
        if val_loss:
            print(f"    验证损失: {val_loss[0]:.4f} -> {val_loss[-1]:.4f}")
        if val_acc:
            print(f"    验证准确率: {val_acc[0]:.4f} -> {val_acc[-1]:.4f}")
        print(f"    曲线图: {save_path}")

    # 四个模型损失对比图
    if len(models_data) >= 2:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('四个模型训练曲线对比', fontsize=16)

        colors = plt.cm.tab10(np.linspace(0, 1, len(models_data)))

        model_names = list(models_data.keys())
        all_loss_data = []
        all_acc_data = []

        for mn in model_names:
            cvg = models_data[mn].get('convergence', {})
            if cvg:
                all_loss_data.append((mn, cvg.get('train_loss', []), cvg.get('val_loss', [])))
                all_acc_data.append((mn, cvg.get('val_acc', [])))

        # 训练损失对比
        ax = axes[0, 0]
        for i, (mn, tl, vl) in enumerate(all_loss_data):
            if tl:
                ax.plot(range(1, len(tl)+1), tl, color=colors[i], label=mn, linewidth=2)
        ax.set_xlabel('训练轮次 (Epoch)')
        ax.set_ylabel('训练损失')
        ax.set_title('训练损失对比')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 验证损失对比
        ax = axes[0, 1]
        for i, (mn, tl, vl) in enumerate(all_loss_data):
            if vl:
                ax.plot(range(1, len(vl)+1), vl, color=colors[i], label=mn, linewidth=2)
        ax.set_xlabel('训练轮次 (Epoch)')
        ax.set_ylabel('验证损失')
        ax.set_title('验证损失对比')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 验证准确率对比
        ax = axes[1, 0]
        for i, (mn, acc) in enumerate(all_acc_data):
            if acc:
                ax.plot(range(1, len(acc)+1), acc, color=colors[i], label=mn, linewidth=2)
        ax.set_xlabel('训练轮次 (Epoch)')
        ax.set_ylabel('验证准确率')
        ax.set_title('验证准确率对比')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 最终准确率柱状图
        ax = axes[1, 1]
        final_accs = []
        valid_names = []
        for i, (mn, acc) in enumerate(all_acc_data):
            if acc:
                final_accs.append(acc[-1])
                valid_names.append(mn)
        if final_accs:
            x_pos = np.arange(len(valid_names))
            bars = ax.bar(x_pos, final_accs, color=colors[:len(valid_names)])
            ax.set_xlabel('模型')
            ax.set_ylabel('最终验证准确率')
            ax.set_title('最终准确率对比')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(valid_names, rotation=45, ha='right')
            ax.grid(True, alpha=0.3)
            for bar, v in zip(bars, final_accs):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{v:.4f}',
                       ha='center', va='bottom', fontsize=9)
        else:
            ax.text(0.5, 0.5, '无准确率数据', ha='center', va='center', transform=ax.transAxes)

        plt.tight_layout()
        compare_path = output_dir / "models_comparison.png"
        plt.savefig(compare_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n所有模型对比图: {compare_path}")

    print(f"\n所有曲线已保存到: {output_dir}")


def main():
    """主函数"""
    print("="*80)
    print("训练曲线绘制工具")
    print("="*80)

    # 设置中文字体
    setup_chinese_font()

    # 1. 从 results_all.json 绘制四个模型曲线
    plot_from_results_json()

    # 2. 查找日志文件绘制更多细节
    logs_dir = Path("outputs/logs")
    if logs_dir.exists():
        log_files = list(logs_dir.glob("**/training_log.csv"))
        if log_files:
            print(f"\n找到 {len(log_files)} 个训练日志文件")

            output_dir = Path("outputs/visualizations/training_curves")
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"输出目录: {output_dir}")

            success_count = 0
            for log_file in log_files:
                print(f"\n处理: {log_file}")
                if plot_single_model_log(log_file, output_dir):
                    success_count += 1

            plot_all_models_comparison(log_files, output_dir)

            print(f"\n完成! 成功处理 {success_count}/{len(log_files)} 个模型")
        else:
            print("\n未找到 training_log.csv 文件，跳过日志绘制")
    else:
        print("\n日志目录不存在，跳过日志绘制")

    print("="*80)
    print("所有图表已生成!")
    print("="*80)


if __name__ == "__main__":
    main()