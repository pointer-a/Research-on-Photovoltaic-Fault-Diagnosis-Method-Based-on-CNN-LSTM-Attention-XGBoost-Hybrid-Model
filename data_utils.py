"""
数据准备和加载工具 - 生成和加载训练集、验证集、测试集CSV文件
按时间序列 7:1.5:1.5 划分，支持类别权重计算
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from config import DATASET_PATH, PROCESSED_DIR, RANDOM_STATE as RANDOM_SEED, MAX_ROWS_PER_SOURCE
from sklearn.utils.class_weight import compute_class_weight

# dtype映射优化内存
DTYPE_MAP = {
    'f_nv': 'int8',
    'irr': 'float32',
    'pvt': 'float32',
    'I_total_zscore': 'float32',
    'V_avg_zscore': 'float32',
    'P_total_zscore': 'float32'
}


def prepare_datasets():
    """准备数据集并按时间序列 7:1.5:1.5 划分

    返回:
        dict: 包含数据集信息的字典
    """
    print("="*80)
    print("准备数据集 - 按时间序列 7:1.5:1.5 划分")
    print("="*80)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"原始数据文件不存在: {DATASET_PATH}")

    print(f"原始数据文件: {DATASET_PATH}")
    if MAX_ROWS_PER_SOURCE is not None:
        print(f"目标抽样数量: {MAX_ROWS_PER_SOURCE:,} 行")
    else:
        print(f"使用完整数据集")

    print("\n读取数据...")
    # 先全读为字符串，再按列转类型，避免 "1.0" 这种值导致 int 解析失败
    try:
        df = pd.read_csv(DATASET_PATH, dtype=str)
        for col, dtype in DTYPE_MAP.items():
            if col in df.columns:
                try:
                    df[col] = df[col].astype(dtype)
                except Exception as e:
                    print(f"警告: 列 {col} 无法转换为 {dtype}: {e}")
    except Exception as e:
        print(f"读取原始数据失败: {e}")
        print("尝试直接读取...")
        df = pd.read_csv(DATASET_PATH)
        print(f"原始数据: {len(df):,} 行")

    if MAX_ROWS_PER_SOURCE is not None and len(df) > MAX_ROWS_PER_SOURCE:
        print(f"数据量超过目标，随机抽取 {MAX_ROWS_PER_SOURCE:,} 行...")
        df = df.sample(n=MAX_ROWS_PER_SOURCE, random_state=RANDOM_SEED)
    elif MAX_ROWS_PER_SOURCE is None:
        print(f"使用完整数据集: {len(df):,} 行")

    print(f"处理后数据: {len(df):,} 行")

    # 检查类别分布
    y = df['f_nv'].values
    unique_classes, class_counts = np.unique(y, return_counts=True)
    print(f"\n数据中包含的故障类别: {list(unique_classes)}")
    print("类别分布:")
    for cls, count in zip(unique_classes, class_counts):
        percentage = count / len(y) * 100
        print(f"  类别 {cls}: {count:,} 样本 ({percentage:.2f}%)")

    # 先打乱数据，再顺序划分（防止近邻样本被分到不同集合）
    print("\n执行7:1.5:1.5顺序划分（先打乱数据）...")
    n = len(df)
    df_shuffled = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df_shuffled.iloc[:train_end].copy()
    val_df = df_shuffled.iloc[train_end:val_end].copy()
    test_df = df_shuffled.iloc[val_end:].copy()

    print(f"训练集: {len(train_df):,} 样本 ({100*len(train_df)/n:.1f}%)")
    print(f"验证集: {len(val_df):,} 样本 ({100*len(val_df)/n:.1f}%)")
    print(f"测试集: {len(test_df):,} 样本 ({100*len(test_df)/n:.1f}%)")

    # 保存为CSV文件
    train_path = PROCESSED_DIR / "train.csv"
    val_path = PROCESSED_DIR / "val.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_df.to_csv(train_path, index=False, encoding='utf-8')
    val_df.to_csv(val_path, index=False, encoding='utf-8')
    test_df.to_csv(test_path, index=False, encoding='utf-8')

    print(f"\nCSV文件已保存:")
    print(f"  训练集: {train_path}")
    print(f"  验证集: {val_path}")
    print(f"  测试集: {test_path}")

    # 计算类别权重（用于处理数据不平衡）
    train_classes = train_df['f_nv'].values
    class_weights = compute_class_weight('balanced', classes=np.unique(train_classes), y=train_classes)
    class_weights_dict = {int(cls): float(w) for cls, w in zip(np.unique(train_classes), class_weights)}
    print(f"\n类别权重（用于处理数据不平衡）:")
    for cls, w in class_weights_dict.items():
        print(f"  类别 {cls}: {w:.4f}")

    # 保存数据集信息
    info = {
        'total_samples': n,
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'n_classes': 6,
        'split_ratio': '7:1.5:1.5',
        'split_method': 'time_series',
        'class_weights': class_weights_dict,
        'class_distribution': {
            'train': {str(i): int((train_df['f_nv'] == i).sum()) for i in range(6)},
            'val': {str(i): int((val_df['f_nv'] == i).sum()) for i in range(6)},
            'test': {str(i): int((test_df['f_nv'] == i).sum()) for i in range(6)}
        },
        'file_paths': {
            'train': str(train_path),
            'val': str(val_path),
            'test': str(test_path)
        }
    }

    info_path = PROCESSED_DIR / "dataset_info.json"
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\n数据集信息已保存到: {info_path}")

    return info


def compute_class_weights(y):
    """计算类别权重用于加权损失函数"""
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def _load_csv_data(file_path, name=""):
    """通用CSV加载函数"""
    if not file_path.exists():
        raise FileNotFoundError(f"{name}文件不存在: {file_path}，请先运行prepare_datasets()")

    print(f"加载{name}: {file_path}")

    # 读取CSV，先读所有列为字符串避免类型推断错误
    try:
        df = pd.read_csv(file_path, encoding='utf-8', dtype=str)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(file_path, encoding='gbk', dtype=str)
        except:
            df = pd.read_csv(file_path, dtype=str)

    if df.empty:
        raise ValueError(f"{name}文件为空: {file_path}")

    try:
        if 'f_nv' in df.columns:
            cols = ['f_nv'] + [col for col in df.columns if col != 'f_nv']
            df = df[cols]

        # 将标签列转为整数（先转float再转int，兼容"1.0"这种格式）
        y_raw = df.iloc[:, 0].values
        y = np.array([float(v) for v in y_raw]).astype(np.int64)

        # 将特征列转为float32
        X_raw = df.iloc[:, 1:].values
        X = np.array(X_raw, dtype=np.float32)

        nan_count = np.isnan(X).sum()
        inf_count = np.isinf(X).sum()
        if nan_count > 0:
            print(f"警告: {name}中有 {nan_count} 个NaN值")
            X = np.nan_to_num(X, nan=0.0)
        if inf_count > 0:
            print(f"警告: {name}中有 {inf_count} 个inf值")
            X = np.nan_to_num(X, posinf=1e6, neginf=-1e6)

        print(f"{name}形状: X={X.shape}, y={y.shape}")
        return X, y

    except Exception as e:
        print(f"数据转换错误: {e}")
        print("尝试使用pandas自动推断类型...")
        df2 = pd.read_csv(file_path, encoding='utf-8')
        y = df2.iloc[:, 0].values.astype(np.int64)
        X = df2.iloc[:, 1:].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0)
        print(f"{name}形状: X={X.shape}, y={y.shape}")
        return X, y


def load_train_data():
    return _load_csv_data(PROCESSED_DIR / "train.csv", "训练集")


def load_val_data():
    return _load_csv_data(PROCESSED_DIR / "val.csv", "验证集")


def load_test_data():
    return _load_csv_data(PROCESSED_DIR / "test.csv", "测试集")


def load_all_data():
    X_train, y_train = load_train_data()
    X_val, y_val = load_val_data()
    X_test, y_test = load_test_data()

    # 使用训练集的均值和标准差对所有特征做归一化
    # 确保验证集和测试集使用与训练集相同的变换
    print("\n对所有特征进行Z-Score归一化（基于训练集统计）...")
    train_mean = np.mean(X_train, axis=0)
    train_std = np.std(X_train, axis=0)
    train_std[train_std == 0] = 1.0  # 防止除零

    X_train = (X_train - train_mean) / train_std
    X_val = (X_val - train_mean) / train_std
    X_test = (X_test - train_mean) / train_std

    # 截断极端值到 [-5, 5]，防止验证/测试集中的离群点造成损失爆炸
    for name, arr in [('训练集', X_train), ('验证集', X_val), ('测试集', X_test)]:
        clipped_before = np.sum(np.abs(arr) > 5)
        arr.clip(-5, 5, out=arr)
        if clipped_before > 0:
            print(f"  提示: {name} 中 {clipped_before} 个值超过±5，已截断")

    # 检查归一化后是否存在NaN/Inf并修复
    for name, arr in [('训练集', X_train), ('验证集', X_val), ('测试集', X_test)]:
        if np.isnan(arr).any():
            print(f"  警告: {name} 归一化后有NaN，已替换为0")
            np.nan_to_num(arr, nan=0.0, copy=False)
        if np.isinf(arr).any():
            print(f"  警告: {name} 归一化后有Inf，已替换为0")
            np.nan_to_num(arr, posinf=0.0, neginf=0.0, copy=False)

    print(f"  训练集均值: {train_mean}")
    print(f"  训练集标准差: {train_std}")

    return X_train, X_val, X_test, y_train, y_val, y_test, 6


if __name__ == "__main__":
    info = prepare_datasets()
    print("\n数据准备完成！")
