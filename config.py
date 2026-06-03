"""光伏故障检测建模配置"""
from pathlib import Path

# 数据路径
DATASET_PATH = Path(r"E:\统计建模数据2\dataset_combined_standardized_merged_converted.csv")

# 输出目录
OUT_DIR = Path(__file__).resolve().parent / "outputs"
PROCESSED_DIR = Path(__file__).resolve().parent / "processed"

# 随机种子
RANDOM_STATE = 42

# 抽样数据大小（使用完整数据集）
MAX_ROWS_PER_SOURCE = None  # 使用完整数据集

# 训练参数
BATCH_SIZE = 2048
EPOCHS = 60
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
HIDDEN_LSTM = 64
CNN_CHANNELS = [32, 32, 32]
DROPOUT = 0.4                    # 增加dropout抑制抖动

# 优化器
OPTIMIZER = 'adamw'          # 使用 AdamW（原模型验证过的）

# 处理数据不平衡
USE_CLASS_WEIGHTS = False  # 关掉，防止训练损失被稀有类权重拉高
USE_FOCAL_LOSS = False  # 使用普通CrossEntropyLoss，损失值更低更直观
FOCAL_GAMMA = 1.0            # 适中 gamma

# 梯度裁剪
GRAD_CLIP_NORM = 1.0
GRAD_CLIP_VALUE = 1.0

# 学习率调度
USE_LR_SCHEDULER = True
LR_WARMUP_EPOCHS = 10     # 100轮热身5轮

# 标签平滑
USE_LABEL_SMOOTHING = False  # 关掉标签平滑
LABEL_SMOOTHING_EPS = 0.0

# 保存和日志
SAVE_EVERY_EPOCH = True
SAVE_BEST_MODEL = True
LOG_DIR = OUT_DIR / "logs"
MODEL_SAVE_DIR = OUT_DIR / "models"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
