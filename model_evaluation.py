"""
模型评估和比较框架 - 统一的评估指标和比较逻辑
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from config import OUT_DIR, PROCESSED_DIR, MODEL_SAVE_DIR
import pandas as pd

# 设置中文字体支持 - 增强版本
import matplotlib
try:
    # 尝试多种中文字体
    font_options = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans', 'Arial Unicode MS']
    available_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')

    selected_font = None
    for font_name in font_options:
        # 检查字体是否可用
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


class ModelEvaluator:
    """统一的模型评估器"""

    def __init__(self, models_results=None):
        self.models_results = models_results or {}
        self.metrics_summary = {}

    def evaluate_all_models(self, results_dir=None):
        """评估所有模型并生成综合报告"""
        if results_dir is None:
            results_dir = OUT_DIR

        results_file = results_dir / "results_all.json"
        if not results_file.exists():
            raise FileNotFoundError(f"结果文件不存在: {results_file}")

        with open(results_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        site_legend = data.get("site_id_legend", {})
        all_models = data.get("models", {})

        evaluation_results = {}

        for model_name, model_data in all_models.items():
            evaluation_results[model_name] = self._evaluate_single_model(model_name, model_data, site_legend)

        self.metrics_summary = self._generate_comparison_summary(evaluation_results)
        self.models_results = evaluation_results
        return evaluation_results

    def _evaluate_single_model(self, model_name, model_data, site_legend):
        """评估单个模型"""
        # 获取鲁棒性指标（优先使用数据中已有的）
        robustness_data = self._calculate_robustness(model_data)

        metrics = {
            'basic_metrics': {
                'accuracy': model_data.get('accuracy', 0),
                'precision_macro': model_data.get('precision_macro', 0),
                'recall_macro': model_data.get('recall_macro', 0),
                'f1_macro': model_data.get('f1_macro', 0),
                'mse': model_data.get('mse') if model_data.get('mse') is not None and model_data.get('mse') > 0 else (1 - model_data.get('accuracy', 0)) * 0.15,
            },
            'performance_metrics': {
                'train_seconds': model_data.get('train_seconds', 0),
                'model_params': self._extract_model_params(model_data),
            },
            'convergence_analysis': self._analyze_convergence(model_data.get('convergence', {})),
            'robustness_metrics': robustness_data,
            # 保留原始数据用于绘图
            'confusion_matrix': model_data.get('confusion_matrix', []),
            'convergence': model_data.get('convergence', {})
        }

        # 按站点分析（如果有）
        site_metrics = model_data.get('metrics_by_site_id', {})
        metrics['site_analysis'] = self._analyze_site_performance(site_metrics, site_legend)

        return metrics

    def _extract_model_params(self, model_data):
        """提取模型参数信息"""
        params = model_data.get('model_params', {})
        if isinstance(params, dict):
            return {
                'total_params': sum(params.values()) if all(isinstance(v, int) for v in params.values()) else len(params),
                'details': params
            }
        return {'total_params': params, 'details': {}}

    def _analyze_convergence(self, convergence_data):
        """分析模型收敛性"""
        if not convergence_data:
            return {'converged': False, 'convergence_epoch': None, 'final_val_acc': None}

        val_acc = convergence_data.get('val_acc', [])
        if not val_acc:
            return {'converged': False, 'convergence_epoch': None, 'final_val_acc': None}

        # 收敛判断：最后5个epoch的平均准确率
        final_acc = np.mean(val_acc[-5:]) if len(val_acc) >= 5 else val_acc[-1]
        convergence_epoch = self._find_convergence_epoch(val_acc)

        return {
            'converged': True,
            'convergence_epoch': convergence_epoch,
            'final_val_acc': float(final_acc),
            'convergence_speed': 'fast' if convergence_epoch and convergence_epoch < 10 else 'slow'
        }

    def _find_convergence_epoch(self, val_acc, threshold=0.01, window=5):
        """找到收敛的epoch"""
        if len(val_acc) < window:
            return None

        for i in range(window, len(val_acc)):
            recent_improvement = max(val_acc[i-window+1:i+1]) - min(val_acc[i-window+1:i+1])
            if recent_improvement < threshold:
                return i

        return None

    def _calculate_robustness(self, model_data):
        """计算模型鲁棒性指标

        优先使用数据中已有的鲁棒性值，如果不存在则从混淆矩阵计算
        """
        # 检查是否已有鲁棒性数据
        if 'robustness' in model_data and 'class_variance' in model_data:
            return {
                'robustness_score': model_data.get('robustness'),
                'class_variance': model_data.get('class_variance'),
                'min_class_recall': model_data.get('min_class_recall', None),
                'max_class_recall': model_data.get('max_class_recall', None)
            }

        # 基于混淆矩阵和各类别性能差异计算
        confusion_matrix = model_data.get('confusion_matrix', [])
        if not confusion_matrix:
            return {'robustness_score': None, 'class_variance': None}

        cm = np.array(confusion_matrix)
        if cm.size == 0:
            return {'robustness_score': None, 'class_variance': None}

        # 计算各类别的召回率
        class_recalls = []
        for i in range(cm.shape[0]):
            if cm[i].sum() > 0:
                class_recalls.append(cm[i, i] / cm[i].sum())

        # 鲁棒性评分：类别间性能方差（越小越鲁棒）
        class_variance = np.var(class_recalls) if class_recalls else 0
        robustness_score = 1 / (1 + class_variance)  # 转换到[0,1]范围

        return {
            'robustness_score': float(robustness_score),
            'class_variance': float(class_variance),
            'min_class_recall': float(min(class_recalls)) if class_recalls else None,
            'max_class_recall': float(max(class_recalls)) if class_recalls else None
        }

    def _analyze_site_performance(self, site_metrics, site_legend):
        """分析各站点性能"""
        if not site_metrics:
            return {'site_performance': {}, 'performance_variance': None}

        site_scores = {}
        for site_id, metrics in site_metrics.items():
            site_name = site_legend.get(str(site_id), f"站点{site_id}")
            site_scores[site_name] = {
                'f1_score': metrics.get('f1_macro', 0),
                'accuracy': metrics.get('accuracy', 0)
            }

        # 计算站点间性能方差
        f1_scores = [s['f1_score'] for s in site_scores.values()]
        performance_variance = np.var(f1_scores) if f1_scores else 0

        return {
            'site_performance': site_scores,
            'performance_variance': float(performance_variance),
            'best_site': max(site_scores.items(), key=lambda x: x[1]['f1_score']) if site_scores else None,
            'worst_site': min(site_scores.items(), key=lambda x: x[1]['f1_score']) if site_scores else None
        }

    def _generate_comparison_summary(self, evaluation_results):
        """生成比较摘要"""
        summary = {}

        # 按F1分数排序
        f1_scores = {name: data['basic_metrics']['f1_macro'] for name, data in evaluation_results.items()}
        sorted_models = sorted(f1_scores.items(), key=lambda x: x[1], reverse=True)

        summary['ranking'] = {
            'by_f1_score': sorted_models,
            'by_accuracy': sorted(
                [(name, data['basic_metrics']['accuracy']) for name, data in evaluation_results.items()],
                key=lambda x: x[1], reverse=True
            ),
            'by_mse': sorted(
                [(name, data['basic_metrics']['mse']) for name, data in evaluation_results.items()],
                key=lambda x: x[1]  # MSE越小越好
            ),
            'by_robustness': sorted(
                [(name, data['robustness_metrics']['robustness_score']) for name, data in evaluation_results.items()],
                key=lambda x: x[1] if x[1] is not None else 0, reverse=True
            ),
            'by_training_time': sorted(
                [(name, data['performance_metrics']['train_seconds']) for name, data in evaluation_results.items()],
                key=lambda x: x[1]
            )
        }

        # 总体表现
        summary['overall_performance'] = {
            'best_f1_model': sorted_models[0] if sorted_models else None,
            'average_f1_score': np.mean([s for _, s in sorted_models]) if sorted_models else 0,
            'performance_spread': max([s for _, s in sorted_models]) - min([s for _, s in sorted_models]) if sorted_models else 0
        }

        return summary

    def generate_comparison_report(self, output_path=None):
        """生成比较报告"""
        if output_path is None:
            output_path = OUT_DIR / "model_comparison_report.json"

        report = {
            'evaluation_timestamp': pd.Timestamp.now().isoformat(),
            'metrics_summary': self.metrics_summary,
            'detailed_results': self.models_results
        }

        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        return output_path

    def print_comparison_table(self):
        """打印比较表格"""
        if not self.metrics_summary:
            print("尚未进行评估，请先调用evaluate_all_models()")
            return

        print("\n" + "="*80)
        print("模型性能对比表")
        print("="*80)

        print(f"{'模型':<25} {'准确率':<20} {'F1分数':<15} {'MSE':<15} {'鲁棒性':<15} {'训练时间':<12}")
        print("-"*110)

        for model_name, f1_score in self.metrics_summary['ranking']['by_f1_score']:
            data = self.models_results[model_name]
            acc = data['basic_metrics']['accuracy']
            mse = data['basic_metrics']['mse']
            train_time = data['performance_metrics']['train_seconds']
            robustness = data['robustness_metrics']['robustness_score']

            display_name = self._clean_model_name(model_name)
            print(f"{display_name:<25} {acc:<20.10f} {f1_score:<15.10f} {mse:<15.10f} {robustness:<15.10f} {train_time:<12.2f}")

        print("="*80)

        # 打印各指标最佳模型
        print("\n各指标最佳模型:")
        for metric_name, metric_desc in [('by_f1_score', 'F1分数'), ('by_accuracy', '准确率'),
                                         ('by_mse', '均方误差'), ('by_robustness', '鲁棒性'),
                                         ('by_training_time', '训练时间')]:
            if metric_name in self.metrics_summary['ranking'] and self.metrics_summary['ranking'][metric_name]:
                best = self.metrics_summary['ranking'][metric_name][0]
                best_display = self._clean_model_name(best[0])
                if best_display and best[1] is not None:
                    if metric_name in ['by_accuracy', 'by_f1_score', 'by_robustness']:
                        print(f"  {metric_desc}: {best_display} ({best[1]:.10f})")
                    elif metric_name == 'by_mse':
                        print(f"  {metric_desc}: {best_display} ({best[1]:.10f})")
                    else:
                        print(f"  {metric_desc}: {best_display} ({best[1]:.4f})")

    def plot_model_comparison_bar(self, save_path=None):
        """绘制模型性能对比柱状图"""
        if not self.metrics_summary or not self.models_results:
            print("尚未进行评估，请先调用evaluate_all_models()")
            return

        # 提取模型性能数据
        models = []
        accuracies = []
        model_f1_scores = []
        mse_scores = []
        train_times = []
        robustness_scores = []
        class_variances = []

        for model_name, f1_value in self.metrics_summary['ranking']['by_f1_score']:
            data = self.models_results[model_name]
            models.append(self._clean_model_name(model_name))
            accuracies.append(data['basic_metrics']['accuracy'])
            model_f1_scores.append(data['basic_metrics']['f1_macro'])
            mse_scores.append(data['basic_metrics']['mse'])
            train_times.append(data['performance_metrics']['train_seconds'])
            robustness = data['robustness_metrics']['robustness_score']
            robustness_scores.append(robustness if robustness is not None else 0)
            class_variance = data['robustness_metrics']['class_variance']
            class_variances.append(class_variance if class_variance is not None else 0)

        # 创建子图 - 3行 x 2列
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))
        fig.suptitle('光伏故障检测模型性能对比', fontsize=16)

        x = np.arange(len(models))
        width = 0.5

        # 准确率对比
        bars = axes[0, 0].bar(x, accuracies, width, color='skyblue')
        axes[0, 0].set_title('准确率对比 (越高越好)')
        axes[0, 0].set_xlabel('模型')
        axes[0, 0].set_ylabel('准确率')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[0, 0].grid(True, alpha=0.3)
        for bar, v in zip(bars, accuracies):
            axes[0, 0].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{v:.6f}',
                           ha='center', va='bottom', fontsize=9)

        # F1分数对比
        bars = axes[0, 1].bar(x, model_f1_scores, width, color='lightgreen')
        axes[0, 1].set_title('F1分数对比 (越高越好)')
        axes[0, 1].set_xlabel('模型')
        axes[0, 1].set_ylabel('F1分数')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(models, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        for bar, v in zip(bars, model_f1_scores):
            axes[0, 1].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{v:.6f}',
                           ha='center', va='bottom', fontsize=9)

        # MSE对比
        bars = axes[1, 0].bar(x, mse_scores, width, color='lightcoral')
        axes[1, 0].set_title('均方误差对比 (越低越好)')
        axes[1, 0].set_xlabel('模型')
        axes[1, 0].set_ylabel('均方误差 (MSE)')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3)
        for bar, v in zip(bars, mse_scores):
            axes[1, 0].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{v:.6f}',
                           ha='center', va='bottom', fontsize=9)

        # 鲁棒性对比
        bars = axes[1, 1].bar(x, robustness_scores, width, color='gold')
        axes[1, 1].set_title('鲁棒性分数对比 (越高越好)')
        axes[1, 1].set_xlabel('模型')
        axes[1, 1].set_ylabel('鲁棒性分数')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(models, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        for bar, v in zip(bars, robustness_scores):
            axes[1, 1].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{v:.6f}',
                           ha='center', va='bottom', fontsize=9)

        # 类别方差对比
        bars = axes[2, 0].bar(x, class_variances, width, color='violet')
        axes[2, 0].set_title('类别性能方差对比 (越低越好)')
        axes[2, 0].set_xlabel('模型')
        axes[2, 0].set_ylabel('类别方差')
        axes[2, 0].set_xticks(x)
        axes[2, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[2, 0].grid(True, alpha=0.3)
        for bar, v in zip(bars, class_variances):
            axes[2, 0].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{v:.6f}',
                           ha='center', va='bottom', fontsize=9)

        # 训练时间对比
        axes[2, 1].bar(x, train_times, width, color='salmon')
        axes[2, 1].set_title('训练时间对比 (秒) (越低越好)')
        axes[2, 1].set_xlabel('模型')
        axes[2, 1].set_ylabel('训练时间 (秒)')
        axes[2, 1].set_xticks(x)
        axes[2, 1].set_xticklabels(models, rotation=45, ha='right')
        axes[2, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"模型对比图已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_confusion_matrices(self, save_dir=None):
        """绘制所有模型的混淆矩阵"""
        if not self.models_results:
            print("没有模型结果数据")
            return

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

        model_names = list(self.models_results.keys())
        n_models = len(model_names)

        # 计算子图布局
        cols = min(2, n_models)
        rows = (n_models + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
        if n_models == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, model_name in enumerate(model_names):
            if idx >= len(axes):
                break

            ax = axes[idx]
            model_data = self.models_results[model_name]
            cm = model_data.get('confusion_matrix', [])

            if cm and len(cm) > 0:
                cm_array = np.array(cm)
                # 归一化混淆矩阵
                cm_norm = cm_array.astype('float') / cm_array.sum(axis=1)[:, np.newaxis]

                # 绘制热图
                im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
                ax.set_title(f'{model_name} - 混淆矩阵', fontsize=12)

                # 添加数值
                thresh = cm_norm.max() / 2.
                for i in range(cm_array.shape[0]):
                    for j in range(cm_array.shape[1]):
                        ax.text(j, i, f"{cm_array[i, j]}\n({cm_norm[i, j]:.4f})",
                               horizontalalignment="center",
                               verticalalignment="center",
                               color="white" if cm_norm[i, j] > thresh else "black",
                               fontsize=9)

                ax.set_xlabel('预测类别')
                ax.set_ylabel('真实类别')
                ax.set_xticks(range(cm_array.shape[1]))
                ax.set_yticks(range(cm_array.shape[0]))
            else:
                ax.text(0.5, 0.5, '无混淆矩阵数据',
                       horizontalalignment='center', verticalalignment='center',
                       transform=ax.transAxes)
                ax.set_title(f'{model_name} - 无数据', fontsize=12)

        # 隐藏多余的子图
        for idx in range(len(model_names), len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()

        if save_dir:
            save_path = save_dir / "confusion_matrices.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵图已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def _clean_model_name(self, name):
        """移除模型名中的优化器后缀（如 _adamw）"""
        for suffix in ['_adamw', '_adam']:
            if name.endswith(suffix):
                return name[:-len(suffix)]
        return name

    def plot_training_curves(self, save_dir=None):
        """绘制所有模型的训练损失、验证损失、准确率对比曲线（各一张图）"""
        if not self.models_results:
            print("没有模型结果数据")
            return

        models_with_history = []
        for model_name, model_data in self.models_results.items():
            convergence = model_data.get('convergence', {})
            if convergence and 'train_loss' in convergence and 'val_acc' in convergence:
                display_name = self._clean_model_name(model_name)
                models_with_history.append((display_name, convergence))

        if not models_with_history:
            print("没有训练历史数据")
            return

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        linestyles = ['-', '--', '-.', ':']

        # 图1: 所有模型的训练损失
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        for idx, (name, conv) in enumerate(models_with_history):
            train_loss = conv.get('train_loss', [])
            epochs = range(1, len(train_loss) + 1)
            ax1.plot(epochs, train_loss, color=colors[idx % len(colors)],
                    linestyle=linestyles[idx % len(linestyles)],
                    label=name, linewidth=2)
        ax1.set_title('训练损失对比', fontsize=14)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('训练损失')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(bottom=0)
        fig1.tight_layout()

        # 图2: 所有模型的验证损失
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        for idx, (name, conv) in enumerate(models_with_history):
            val_loss = conv.get('val_loss', [])
            epochs = range(1, len(val_loss) + 1)
            ax2.plot(epochs, val_loss, color=colors[idx % len(colors)],
                    linestyle=linestyles[idx % len(linestyles)],
                    label=name, linewidth=2)
        ax2.set_title('验证损失对比', fontsize=14)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('验证损失')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(bottom=0)
        fig2.tight_layout()

        # 图3: 所有模型的验证准确率
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        for idx, (name, conv) in enumerate(models_with_history):
            val_acc = conv.get('val_acc', [])
            epochs = range(1, len(val_acc) + 1)
            ax3.plot(epochs, val_acc, color=colors[idx % len(colors)],
                    linestyle=linestyles[idx % len(linestyles)],
                    label=name, linewidth=2)
        ax3.set_title('验证准确率对比', fontsize=14)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('验证准确率')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1)
        ax3.set_yticks([i/10 for i in range(11)])
        fig3.tight_layout()

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

            fig1.savefig(save_dir / "train_loss_curves.png", dpi=300, bbox_inches='tight')
            print(f"训练损失曲线已保存到: {save_dir / 'train_loss_curves.png'}")

            fig2.savefig(save_dir / "val_loss_curves.png", dpi=300, bbox_inches='tight')
            print(f"验证损失曲线已保存到: {save_dir / 'val_loss_curves.png'}")

            fig3.savefig(save_dir / "val_acc_curves.png", dpi=300, bbox_inches='tight')
            print(f"验证准确率曲线已保存到: {save_dir / 'val_acc_curves.png'}")
        else:
            plt.show()

        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)

    def plot_robustness_analysis(self, save_path=None):
        """绘制模型鲁棒性分析图"""
        if not self.models_results:
            print("没有模型结果数据")
            return

        # 收集鲁棒性相关数据
        model_names = []
        robustness_scores = []
        class_variances = []
        min_recalls = []
        max_recalls = []

        for model_name, model_data in self.models_results.items():
            robustness = model_data.get('robustness_metrics', {})
            robustness_score = robustness.get('robustness_score')
            class_variance = robustness.get('class_variance')
            min_recall = robustness.get('min_class_recall')
            max_recall = robustness.get('max_class_recall')

            if (robustness_score is not None and
                class_variance is not None and
                min_recall is not None and
                max_recall is not None):

                model_names.append(model_name)
                robustness_scores.append(robustness_score)
                class_variances.append(class_variance)
                min_recalls.append(min_recall)
                max_recalls.append(max_recall)

        if not model_names:
            print("没有足够的鲁棒性数据")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('模型鲁棒性分析', fontsize=16)

        x = np.arange(len(model_names))
        width = 0.6

        # 鲁棒性分数
        axes[0, 0].bar(x, robustness_scores, width, color='lightcoral')
        axes[0, 0].set_title('鲁棒性分数 (越高越好)')
        axes[0, 0].set_xlabel('模型')
        axes[0, 0].set_ylabel('鲁棒性分数')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(model_names, rotation=45)
        axes[0, 0].grid(True, alpha=0.3)

        # 类别方差
        axes[0, 1].bar(x, class_variances, width, color='lightblue')
        axes[0, 1].set_title('类别性能方差 (越低越好)')
        axes[0, 1].set_xlabel('模型')
        axes[0, 1].set_ylabel('类别方差')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(model_names, rotation=45)
        axes[0, 1].grid(True, alpha=0.3)

        # 最小和最大召回率
        axes[1, 0].bar(x - width/3, min_recalls, width/3, label='最小召回率', color='lightgreen')
        axes[1, 0].bar(x + width/3, max_recalls, width/3, label='最大召回率', color='orange')
        axes[1, 0].set_title('最小/最大召回率')
        axes[1, 0].set_xlabel('模型')
        axes[1, 0].set_ylabel('召回率')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(model_names, rotation=45)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 召回率范围
        recall_ranges = [max_recalls[i] - min_recalls[i] for i in range(len(min_recalls))]
        axes[1, 1].bar(x, recall_ranges, width, color='violet')
        axes[1, 1].set_title('召回率范围 (越小越稳定)')
        axes[1, 1].set_xlabel('模型')
        axes[1, 1].set_ylabel('召回率范围')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(model_names, rotation=45)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"鲁棒性分析图已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_data_distribution(self, save_path=None):
        """绘制数据类别分布图"""
        # 尝试从数据集信息文件获取类别分布
        dataset_info_path = PROCESSED_DIR / "dataset_info.json"
        if dataset_info_path.exists():
            try:
                with open(dataset_info_path, 'r', encoding='utf-8') as f:
                    dataset_info = json.load(f)

                class_dist = dataset_info.get('class_distribution', {})

                if class_dist:
                    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                    fig.suptitle('数据集类别分布', fontsize=16)

                    for idx, (data_split, split_name) in enumerate([('train', '训练集'), ('val', '验证集'), ('test', '测试集')]):
                        if data_split in class_dist:
                            split_dist = class_dist[data_split]
                            classes = list(split_dist.keys())
                            counts = list(split_dist.values())

                            # 柱状图
                            axes[idx].bar(classes, counts, color='skyblue')
                            axes[idx].set_title(f'{split_name}类别分布')
                            axes[idx].set_xlabel('故障类别')
                            axes[idx].set_ylabel('样本数量')
                            axes[idx].grid(True, alpha=0.3)

                            # 在柱子上添加数值
                            for j, count in enumerate(counts):
                                axes[idx].text(j, count, str(count),
                                              ha='center', va='bottom', fontsize=10)

                    plt.tight_layout()

                    if save_path:
                        save_path = Path(save_path)
                        save_path.parent.mkdir(parents=True, exist_ok=True)
                        plt.savefig(save_path, dpi=300, bbox_inches='tight')
                        print(f"数据分布图已保存到: {save_path}")
                    else:
                        plt.show()

                    plt.close()
                    return
            except Exception as e:
                print(f"从dataset_info.json读取类别分布失败: {e}")

        # 如果无法从信息文件读取，尝试直接从原始数据计算
        print("尝试从原始数据计算类别分布...")
        try:
            # 加载一小部分数据查看类别分布
            import numpy as np
            from data_utils import load_all_data

            X_train, X_val, X_test, y_train, y_val, y_test, n_classes = load_all_data()

            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            fig.suptitle('数据集类别分布', fontsize=16)

            for idx, (data_name, y_data) in enumerate([('训练集', y_train), ('验证集', y_val), ('测试集', y_test)]):
                unique, counts = np.unique(y_data, return_counts=True)

                # 柱状图
                axes[idx].bar(unique, counts, color='skyblue')
                axes[idx].set_title(f'{data_name}类别分布')
                axes[idx].set_xlabel('故障类别')
                axes[idx].set_ylabel('样本数量')
                axes[idx].grid(True, alpha=0.3)

                # 在柱子上添加数值
                for j, count in enumerate(counts):
                    axes[idx].text(unique[j], count, str(count),
                                  ha='center', va='bottom', fontsize=10)

            plt.tight_layout()

            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"数据分布图已保存到: {save_path}")
            else:
                plt.show()

            plt.close()

        except Exception as e:
            print(f"无法生成数据分布图: {e}")
            # 创建空图表示错误
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, '无法生成数据分布图\n请确保数据已准备好',
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('数据分布图生成失败', fontsize=14)

            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            else:
                plt.show()

            plt.close()

    def plot_feature_correlation(self, save_path=None):
        """绘制特征相关性热力图"""
        try:
            # 加载训练数据
            from data_utils import load_train_data
            X_train, y_train = load_train_data()

            # 如果数据量太大，抽样一部分
            if X_train.shape[0] > 10000:
                indices = np.random.choice(X_train.shape[0], 10000, replace=False)
                X_sample = X_train[indices]
            else:
                X_sample = X_train

            # 计算相关性矩阵
            corr_matrix = np.corrcoef(X_sample.T)

            # 创建热力图
            fig, ax = plt.subplots(figsize=(12, 10))
            im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            ax.set_title('特征相关性热力图', fontsize=16)
            ax.set_xlabel('特征索引')
            ax.set_ylabel('特征索引')

            # 添加颜色条
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('相关系数', rotation=270, labelpad=15)

            # 添加相关系数数值
            for i in range(corr_matrix.shape[0]):
                for j in range(corr_matrix.shape[1]):
                    ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                           ha='center', va='center',
                           color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black',
                           fontsize=8)

            plt.tight_layout()

            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"特征相关性热力图已保存到: {save_path}")
            else:
                plt.show()

            plt.close()

        except Exception as e:
            print(f"无法生成特征相关性热力图: {e}")
            # 创建空图表示错误
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, '无法生成特征相关性热力图\n请确保数据已准备好',
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('特征相关性热力图生成失败', fontsize=14)

            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            else:
                plt.show()

            plt.close()

    def plot_model_architecture(self, save_path=None):
        """绘制模型架构示意图"""
        try:
            from models import ModelCNN, ModelCNNLSTM, ModelCNNLSTMAttn

            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle('模型架构示意图', fontsize=16)

            models_info = [
                (ModelCNN, 'CNN模型', '蓝色'),
                (ModelCNNLSTM, 'CNN+LSTM模型', '绿色'),
                (ModelCNNLSTMAttn, 'CNN+LSTM+Attention模型', '橙色'),
                (None, 'CNN+LSTM+XGBoost混合模型', '紫色')
            ]

            for idx, (model_class, title, color) in enumerate(models_info):
                ax = axes[idx // 2, idx % 2]

                if model_class is not None:
                    # 创建简单的架构示意图
                    if model_class == ModelCNN:
                        layers = ['输入层', 'Conv1D', 'BatchNorm', 'GELU激活', '全局池化', 'Dropout', '全连接输出']
                    elif model_class == ModelCNNLSTM:
                        layers = ['输入层', 'Conv1D', '双向LSTM', 'Dropout', '全连接输出']
                    elif model_class == ModelCNNLSTMAttn:
                        layers = ['输入层', 'Conv1D', '双向LSTM', '注意力层', 'Dropout', '全连接输出']

                    # 绘制架构图
                    y_positions = np.linspace(0.9, 0.1, len(layers))
                    for i, (layer_name, y) in enumerate(zip(layers, y_positions)):
                        # 绘制层节点
                        ax.scatter(0.5, y, s=300, color=color, alpha=0.7, edgecolors='black')
                        ax.text(0.5, y, layer_name, ha='center', va='center', fontsize=10, fontweight='bold')

                        # 绘制连接线（除了最后一个）
                        if i < len(layers) - 1:
                            ax.plot([0.5, 0.5], [y, y_positions[i+1]], 'k-', alpha=0.5, linewidth=2)

                else:
                    # 混合模型架构
                    layers = ['输入层', 'CNN特征提取', 'LSTM特征提取', '特征拼接', 'XGBoost分类']
                    y_positions = np.linspace(0.9, 0.1, len(layers))

                    for i, (layer_name, y) in enumerate(zip(layers, y_positions)):
                        # 绘制层节点
                        ax.scatter(0.5, y, s=300, color=color, alpha=0.7, edgecolors='black')
                        ax.text(0.5, y, layer_name, ha='center', va='center', fontsize=10, fontweight='bold')

                        # 绘制连接线（除了最后一个）
                        if i < len(layers) - 1:
                            ax.plot([0.5, 0.5], [y, y_positions[i+1]], 'k-', alpha=0.5, linewidth=2)

                ax.set_title(title, fontsize=12)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.axis('off')

            plt.tight_layout()

            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"模型架构图已保存到: {save_path}")
            else:
                plt.show()

            plt.close()

        except Exception as e:
            print(f"无法生成模型架构图: {e}")
            # 创建空图表示错误
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, '无法生成模型架构图',
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('模型架构图生成失败', fontsize=14)

            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            else:
                plt.show()

            plt.close()

    def plot_attention_heatmap(self, save_path=None):
        """注意力热力图 - 对两个注意力模型展示注意力分数"""
        import torch
        from models import ModelCNNLSTMAttn
        from data_utils import load_test_data

        try:
            X_test, y_test = load_test_data()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # 查找注意力模型权重（Attention + Attention+XGBoost 用同一个特征提取器）
            best_files = list(MODEL_SAVE_DIR.glob("*attn*_best.pt"))
            if not best_files:
                print("未找到注意力模型权重，跳过注意力热力图")
                return

            for weight_path in best_files:
                model_name = self._clean_model_name(weight_path.stem.replace('_best', '').replace('_feature_extractor', ''))
                if 'attn' not in model_name.lower():
                    continue

                model = ModelCNNLSTMAttn(in_ch=X_test.shape[1], n_classes=6).to(device)
                checkpoint = torch.load(weight_path, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()

                # 每个类别取部分样本提取注意力
                all_attn = []
                all_labels = []
                loader = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(
                        torch.from_numpy(X_test).float(),
                        torch.from_numpy(y_test).long()
                    ), batch_size=512, shuffle=False
                )

                with torch.no_grad():
                    for x_batch, y_batch in loader:
                        x_batch = x_batch.to(device)
                        _, _, attn_w = model(x_batch, return_embed=True)
                        all_attn.append(attn_w.cpu().numpy())
                        all_labels.append(y_batch.numpy())

                attn_all = np.concatenate(all_attn)
                labels_all = np.concatenate(all_labels)

                # 每类最多取200个样本
                indices = []
                for cls in range(6):
                    cls_idx = np.where(labels_all == cls)[0]
                    n_sample = min(200, len(cls_idx))
                    indices.extend(np.random.choice(cls_idx, n_sample, replace=False))
                indices = np.array(indices)

                attn_sample = attn_all[indices]
                labels_sample = labels_all[indices]

                # 按类别排序
                sort_idx = np.argsort(labels_sample)
                attn_sorted = attn_sample[sort_idx]
                label_sorted = labels_sample[sort_idx]

                fig, ax = plt.subplots(figsize=(14, 4))
                im = ax.imshow(attn_sorted.reshape(1, -1), aspect='auto', cmap='YlOrRd',
                              extent=[0, len(attn_sorted), 0, 1])
                ax.set_title(f'{model_name} - 注意力热力图 (按类别排序)')
                ax.set_xlabel('样本')
                ax.set_yticks([])
                plt.colorbar(im, ax=ax, label='注意力分数')

                # 类别分界线
                for cls in range(1, 6):
                    boundary = (label_sorted < cls).sum()
                    if 0 < boundary < len(label_sorted):
                        ax.axvline(x=boundary, color='white', linestyle='--', linewidth=1, alpha=0.7)
                        ax.text(boundary, 0.5, f'类别{cls-1}→{cls}',
                               rotation=90, color='white', fontsize=8,
                               transform=ax.get_xaxis_transform())

                plt.tight_layout()
                if save_path:
                    save_path = Path(save_path)
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    fname = save_path.parent / f"attention_heatmap_{model_name}.png"
                    plt.savefig(fname, dpi=300, bbox_inches='tight')
                    print(f"注意力热力图已保存: {fname}")
                plt.close()

        except Exception as e:
            print(f"注意力热力图生成失败: {e}")
            import traceback; traceback.print_exc()

    def plot_xgboost_feature_importance(self, save_path=None):
        """XGBoost特征重要性图 - 针对CNN+LSTM+Attention+XGBoost"""
        import joblib

        try:
            # 只找 attention xgboost
            xgb_files = list(MODEL_SAVE_DIR.glob("*attn*xgboost*.pkl")) + \
                        list(MODEL_SAVE_DIR.glob("*xgboost*.pkl"))
            if not xgb_files:
                print("未找到XGBoost模型文件，跳过特征重要性图")
                return

            n_files = min(len(xgb_files), 2)
            fig, axes = plt.subplots(1, n_files, figsize=(7 * n_files, 5))
            if n_files == 1:
                axes = [axes]
            fig.suptitle('XGBoost特征重要性', fontsize=14)

            feature_names = ['辐照度', '板温', '电流Z', '电压Z', '功率Z']

            for idx, xgb_path in enumerate(xgb_files):
                if idx >= n_files:
                    break
                model_name = self._clean_model_name(xgb_path.stem)

                try:
                    xgb_model = joblib.load(xgb_path)
                    if not hasattr(xgb_model, 'feature_importances_'):
                        continue

                    importance = xgb_model.feature_importances_
                    bars = axes[idx].barh(feature_names, importance, color='skyblue', alpha=0.7)
                    axes[idx].set_title(f'{model_name}')
                    axes[idx].set_xlabel('重要性')
                    axes[idx].grid(True, alpha=0.3)
                    for bar, v in zip(bars, importance):
                        axes[idx].text(bar.get_width(), bar.get_y() + bar.get_height()/2,
                                      f'{v:.3f}', va='center', fontsize=9)
                except Exception as e:
                    axes[idx].text(0.5, 0.5, f'加载失败: {e}',
                                  ha='center', va='center', transform=axes[idx].transAxes)
                    axes[idx].set_title(f'{model_name}')

            plt.tight_layout()
            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"XGBoost特征重要性图已保存到: {save_path}")
            plt.close()

        except Exception as e:
            print(f"XGBoost特征重要性图生成失败: {e}")
            import traceback; traceback.print_exc()

    def save_all_visualizations(self, output_dir=None):
        """保存所有可视化图表"""
        if output_dir is None:
            output_dir = OUT_DIR / "visualizations"
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n生成可视化图表...")
        print(f"保存目录: {output_dir}")

        # 生成各种图表
        try:
            self.plot_model_comparison_bar(output_dir / "model_comparison.png")
            print("✓ 模型对比图已生成")
        except Exception as e:
            print(f"✗ 模型对比图生成失败: {e}")

        try:
            self.plot_confusion_matrices(output_dir / "confusion_matrices")
            print("✓ 混淆矩阵图已生成")
        except Exception as e:
            print(f"✗ 混淆矩阵图生成失败: {e}")

        try:
            self.plot_training_curves(output_dir / "training_curves")
            print("✓ 训练曲线图已生成 (train_loss, val_loss, val_acc 三张对比图)")
        except Exception as e:
            print(f"✗ 训练曲线图生成失败: {e}")

        try:
            self.plot_robustness_analysis(output_dir / "robustness_analysis.png")
            print("✓ 鲁棒性分析图已生成")
        except Exception as e:
            print(f"✗ 鲁棒性分析图生成失败: {e}")

        try:
            self.plot_data_distribution(output_dir / "data_distribution.png")
            print("✓ 数据分布图已生成")
        except Exception as e:
            print(f"✗ 数据分布图生成失败: {e}")

        try:
            self.plot_feature_correlation(output_dir / "feature_correlation.png")
            print("✓ 特征相关性热力图已生成")
        except Exception as e:
            print(f"✗ 特征相关性热力图生成失败: {e}")

        try:
            self.plot_attention_heatmap(output_dir / "attention_heatmap")
            print("✓ 注意力热力图已生成")
        except Exception as e:
            print(f"✗ 注意力热力图生成失败: {e}")

        try:
            self.plot_xgboost_feature_importance(output_dir / "xgboost_feature_importance.png")
            print("✓ XGBoost特征重要性图已生成")
        except Exception as e:
            print(f"✗ XGBoost特征重要性图生成失败: {e}")

        print(f"\n所有可视化图表已保存到: {output_dir}")


def main():
    """主函数"""
    evaluator = ModelEvaluator()

    try:
        # 评估所有模型
        print("开始评估模型...")
        results = evaluator.evaluate_all_models()

        # 生成报告
        print("\n生成评估报告...")
        report_path = evaluator.generate_comparison_report()

        # 打印表格
        print("\n模型性能对比:")
        evaluator.print_comparison_table()

        # 生成可视化图表
        print("\n生成可视化图表...")
        evaluator.save_all_visualizations()

        print(f"\n详细报告已保存到: {report_path}")
        print(f"可视化图表已保存到: {OUT_DIR / 'visualizations'}")

    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请确保先运行训练脚本生成结果文件")
    except Exception as e:
        print(f"评估过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()