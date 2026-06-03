# 光伏故障诊断混合模型 (CNN-LSTM-Attention + XGBoost)

基于深度学习与集成学习混合模型的光伏阵列故障诊断系统，支持6类故障识别。

## 模型架构

本系统实现四种模型进行对比实验：

| 模型 | 说明 |
|------|------|
| **CNN** | 3层 Conv1d + 全局池化 + 分类头 |
| **CNN+LSTM** | Conv1d + 双向 LSTM + 分类头 |
| **CNN+LSTM+XGBoost** | CNN+LSTM 提取特征，XGBoost 分类 |
| **CNN+LSTM+Attention+XGBoost** | CNN+LSTM+注意力机制提取特征，XGBoost 分类 |

### 混合模型流程

```
输入特征(5维) → Conv1d → 双向LSTM → 注意力机制 → 特征嵌入 → XGBoost分类
```

## 故障类别

| 类别 | 标签 |
|------|------|
| 正常 | 0 |
| 短路故障 | 1 |
| 劣化故障 | 2 |
| 开路故障 | 3 |
| 部分阴影 | 4 |
| 完全阴影 | 5 |

## 环境要求

- Python ≥ 3.9
- PyTorch ≥ 2.0
- CUDA (推荐，支持GPU加速)

依赖安装：

```bash
pip install -r requirements.txt
```

## 数据

原始数据为 CSV 格式，包含以下特征列：

- `irr` — 辐照度
- `pvt` — 光伏温度
- `I_total_zscore` — 电流 Z-Score
- `V_avg_zscore` — 电压 Z-Score
- `P_total_zscore` — 功率 Z-Score
- `f_nv` — 故障标签 (目标变量)

数据按 **7:1.5:1.5** 比例划分为训练集、验证集、测试集（先打乱再顺序划分）。

## 使用

### 完整流程（训练 + 评估）

```bash
python run.py
```

### 仅绘制已有训练曲线

```bash
python run.py --plot-logs
```

### 配置

训练参数在 [config.py](config.py) 中调整，关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BATCH_SIZE` | 2048 | 批次大小 |
| `EPOCHS` | 60 | 训练轮数 |
| `LEARNING_RATE` | 1e-5 | 学习率 |
| `HIDDEN_LSTM` | 64 | LSTM 隐藏单元数 |
| `DROPOUT` | 0.4 | Dropout 比率 |
| `OPTIMIZER` | adamw | 优化器 |
| `GRAD_CLIP_NORM` | 1.0 | 梯度裁剪阈值 |

### 数据路径

编辑 [config.py](config.py#L5) 中的 `DATASET_PATH` 指向你的原始数据文件。

## 输出

所有输出保存在 `outputs/` 目录：

```
outputs/
├── checkpoints/    # 每个epoch的检查点
├── models/         # 最佳模型权重 (.pt)
├── logs/           # 训练日志
└── visualizations/ # 可视化图表（混淆矩阵、ROC曲线等）
```

## 项目结构

```
pv_modeling/
├── config.py               # 训练配置
├── data_utils.py           # 数据加载与预处理
├── models.py               # 模型定义（CNN/LSTM/Attention）
├── main_train.py           # 训练主脚本
├── model_evaluation.py     # 模型评估与对比
├── run.py                  # 入口脚本
├── plot_training_curves.py # 训练曲线绘制
├── view_models.py          # 模型结构查看
└── requirements.txt        # 依赖清单
```
