"""
主训练脚本 - 使用CSV文件训练四种模型
改进版本：解决梯度爆炸、数据不平衡问题
支持AdamW优化器，使用类别权重和Focal Loss
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import os
os.environ['XGBOOST_BUILD_DOC'] = '0'
import xgboost as xgb

from config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OUT_DIR, PROCESSED_DIR,
    RANDOM_STATE as RANDOM_SEED, SAVE_EVERY_EPOCH, SAVE_BEST_MODEL,
    LOG_DIR, MODEL_SAVE_DIR, CHECKPOINT_DIR, OPTIMIZER,
    USE_CLASS_WEIGHTS, USE_FOCAL_LOSS, FOCAL_GAMMA, GRAD_CLIP_NORM,
    GRAD_CLIP_VALUE, USE_LR_SCHEDULER,
    WEIGHT_DECAY, LR_WARMUP_EPOCHS,
    USE_LABEL_SMOOTHING, LABEL_SMOOTHING_EPS
)
from models import (
    ModelCNN, ModelCNNLSTM, ModelCNNLSTMAttn,
    MODEL_PARAMS, XGBOOST_PARAMS
)
from data_utils import load_all_data, compute_class_weights


class FocalLoss(nn.Module):
    """Focal Loss + 可选标签平滑，防止过自信"""
    def __init__(self, gamma=2.0, weight=None, smoothing=0.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        if self.smoothing > 0:
            # 标签平滑
            n_classes = inputs.size(-1)
            with torch.no_grad():
                true_dist = torch.zeros_like(inputs)
                true_dist.fill_(self.smoothing / (n_classes - 1))
                true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
            log_probs = F.log_softmax(inputs, dim=-1)
            ce_loss = -torch.sum(true_dist * log_probs, dim=-1)
            if self.weight is not None:
                ce_loss = ce_loss * self.weight[targets]
        else:
            ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')

        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑CrossEntropy（用于验证集，替代Focal Loss）"""
    def __init__(self, smoothing=0.1, weight=None, reduction='mean'):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        n_classes = inputs.size(-1)
        log_probs = F.log_softmax(inputs, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        loss = -torch.sum(true_dist * log_probs, dim=-1)
        if self.weight is not None:
            loss = loss * self.weight[targets]

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


def create_dataloader(X, y, batch_size, shuffle=True):
    """创建数据加载器"""
    if not isinstance(X, np.ndarray):
        X = np.array(X, dtype=np.float32)
    else:
        X = X.astype(np.float32)

    if not isinstance(y, np.ndarray):
        y = np.array(y, dtype=np.int64)
    else:
        y = y.astype(np.int64)

    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).long()

    dataset = TensorDataset(X_tensor, y_tensor)
    num_workers = 0 if os.name == 'nt' else 4
    pin_memory = torch.cuda.is_available()

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                     num_workers=num_workers, pin_memory=pin_memory)


def save_model(model, model_name, epoch=None, is_best=False, metrics=None):
    """保存模型权重"""
    MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if is_best:
        if isinstance(model, torch.nn.Module):
            filename = MODEL_SAVE_DIR / f"{model_name}_best.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metrics': metrics if metrics else {}
            }, filename)
        else:
            filename = MODEL_SAVE_DIR / f"{model_name}_best.pkl"
            import joblib
            joblib.dump(model, filename)
    elif epoch is not None:
        if isinstance(model, torch.nn.Module):
            filename = CHECKPOINT_DIR / f"{model_name}_epoch_{epoch:03d}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metrics': metrics if metrics else {}
            }, filename)
        else:
            filename = MODEL_SAVE_DIR / f"{model_name}_final.pkl"
            import joblib
            joblib.dump(model, filename)
    else:
        if isinstance(model, torch.nn.Module):
            filename = MODEL_SAVE_DIR / f"{model_name}_final.pt"
            torch.save(model.state_dict(), filename)
        else:
            filename = MODEL_SAVE_DIR / f"{model_name}_final.pkl"
            import joblib
            joblib.dump(model, filename)

    print(f"模型权重已保存: {filename}")
    return filename


def train_model_with_optimizer(model, train_loader, val_loader, device, model_name, n_classes, optimizer_type='adamw'):
    """使用指定优化器训练模型"""
    model = model.to(device)

    for param in model.parameters():
        param.requires_grad_(True)

    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    if len(trainable_params) == 0:
        raise ValueError(f"模型 {model_name} 没有可训练参数")

    print(f"模型 {model_name} ({optimizer_type}) 有 {len(trainable_params)} 个可训练参数组")

    # 计算类别权重
    class_weights = None
    if USE_CLASS_WEIGHTS:
        all_labels = []
        for _, y_batch in train_loader:
            all_labels.append(y_batch.numpy())
        all_labels = np.concatenate(all_labels)
        weights_dict = compute_class_weights(all_labels)
        class_weights = torch.tensor([weights_dict[i] for i in sorted(weights_dict.keys())], device=device)
        print(f"类别权重: {class_weights.cpu().numpy()}")

    # 选择训练损失函数（Focal Loss + 标签平滑，防止过自信抖动）
    smoothing = LABEL_SMOOTHING_EPS if USE_LABEL_SMOOTHING else 0.0
    if USE_FOCAL_LOSS:
        train_criterion = FocalLoss(gamma=FOCAL_GAMMA, weight=class_weights, smoothing=smoothing)
        print(f"训练使用Focal Loss (gamma={FOCAL_GAMMA}, 标签平滑={smoothing})")
    else:
        train_criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("训练使用带权重的CrossEntropyLoss")

    # 验证损失使用纯 CrossEntropy（不加权、不平滑，作为独立指标）
    val_criterion = nn.CrossEntropyLoss()
    print("验证使用标准CrossEntropyLoss（不加权）")

    # 选择优化器（权重衰减使用配置值）
    if optimizer_type.lower() == 'adamw':
        optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        print(f"使用AdamW优化器 (wd={WEIGHT_DECAY})")
    elif optimizer_type.lower() == 'adam':
        optimizer = torch.optim.Adam(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        print(f"使用Adam优化器 (wd={WEIGHT_DECAY})")
    else:
        raise ValueError(f"不支持的优化器类型: {optimizer_type}")

    # 学习率调度器：先用热身，再用余弦退火
    scheduler = None
    if USE_LR_SCHEDULER:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS - LR_WARMUP_EPOCHS, eta_min=1e-6
        )
        print(f"使用CosineAnnealingLR调度器: T_max={EPOCHS - LR_WARMUP_EPOCHS}, eta_min=1e-6")
    else:
        print(f"使用固定学习率: {LEARNING_RATE}")

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "learning_rate": []}
    best_state = None
    best_acc = -1.0
    best_epoch = -1
    best_metrics = {}

    model_log_dir = LOG_DIR / f"{model_name}_{optimizer_type}"
    model_log_dir.mkdir(parents=True, exist_ok=True)

    log_file = model_log_dir / "training_log.csv"
    if not log_file.exists():
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write("epoch,train_loss,val_loss,val_acc,learning_rate\n")

    print(f"模型 {model_name} ({optimizer_type}) - 开始训练 {EPOCHS} 个epoch")
    print(f"日志目录: {model_log_dir}")

    for epoch in range(EPOCHS):
        # 学习率热身（前LR_WARMUP_EPOCHS个epoch线性增加LR）
        if epoch < LR_WARMUP_EPOCHS:
            warmup_factor = (epoch + 1) / LR_WARMUP_EPOCHS
            current_lr = LEARNING_RATE * warmup_factor
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        elif scheduler is not None and epoch == LR_WARMUP_EPOCHS:
            # 热身结束后恢复初始LR，然后开始余弦退火
            for param_group in optimizer.param_groups:
                param_group['lr'] = LEARNING_RATE

        model.train()
        train_loss = 0.0

        # 训练阶段
        for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = train_criterion(outputs, y_batch)

            # 打印第一个epoch的首批损失，验证模型是从随机开始下降的
            if epoch == 0 and batch_idx == 0:
                print(f"  [诊断] 首批损失={loss.item():.4f} (应≈1.79)", end="")
            elif epoch == 0 and batch_idx == 1:
                print(f" → {loss.item():.4f}")

            loss.backward()
            # 梯度裁剪：先限幅再限范数
            if GRAD_CLIP_VALUE is not None and GRAD_CLIP_VALUE > 0:
                torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=GRAD_CLIP_VALUE)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()

            train_loss += loss.item() * x_batch.size(0)

        train_loss /= len(train_loader.dataset)

        # 验证阶段（使用标准CrossEntropyLoss，不是Focal Loss）
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)

                outputs = model(x_batch)
                loss = val_criterion(outputs, y_batch)

                val_loss += loss.item() * x_batch.size(0)

                _, predicted = torch.max(outputs.data, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()

        val_loss /= len(val_loader.dataset)
        val_acc = correct / total

        # 学习率调度（余弦退火在热身结束后开始）
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None and epoch >= LR_WARMUP_EPOCHS:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["learning_rate"].append(float(current_lr))

        # 保存训练日志
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"{epoch+1},{train_loss:.6f},{val_loss:.6f},{val_acc:.6f},{current_lr:.6f}\n")

        # 保存每个epoch的权重
        if SAVE_EVERY_EPOCH:
            epoch_metrics = {
                'train_loss': float(train_loss),
                'val_loss': float(val_loss),
                'val_acc': float(val_acc),
                'learning_rate': float(current_lr)
            }
            save_model(model, f"{model_name}_{optimizer_type}", epoch=epoch, metrics=epoch_metrics)
            if (epoch + 1) % 10 == 0:
                print(f"  -> 保存第 {epoch+1} 个epoch的检查点")

        # 保存最佳模型（综合准确率和损失）
        combined_score = val_acc - 0.0005 * val_loss  # 平衡准确率和损失
        if combined_score > best_acc and SAVE_BEST_MODEL:
            best_acc = combined_score
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                'epoch': epoch,
                'train_loss': float(train_loss),
                'val_loss': float(val_loss),
                'val_acc': float(val_acc),
                'learning_rate': float(current_lr)
            }
            save_model(model, f"{model_name}_{optimizer_type}", epoch=epoch, is_best=True, metrics=best_metrics)
            print(f"  -> 新的最佳模型! val_acc={val_acc:.4f}, val_loss={val_loss:.4f} (epoch {epoch+1})")

        # 打印进度
        print(f"模型 {model_name} ({optimizer_type}) - Epoch {epoch+1:3d}/{EPOCHS}: "
              f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
              f"val_acc={val_acc:.4f}, lr={current_lr:.6f}")

    # 加载最佳模型状态
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n模型 {model_name} ({optimizer_type}) - 训练完成!")
        print(f"最佳验证准确率: {best_acc:.4f} (epoch {best_epoch+1})")
    else:
        print(f"\n模型 {model_name} ({optimizer_type}) - 训练完成!")

    # 保存最终模型
    save_model(model, f"{model_name}_{optimizer_type}")

    # 保存训练历史
    history_file = model_log_dir / "training_history.json"
    history_file.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )
    print(f"训练历史已保存: {history_file}")

    return model, history


def evaluate_model_with_confusion_matrix(model, test_loader, device, n_classes, model_name):
    """评估模型并计算混淆矩阵"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            outputs = model(x_batch)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.numpy())
            all_probs.append(probs)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.vstack(all_probs) if all_probs else np.array([])

    # 计算指标
    accuracy = float(accuracy_score(all_labels, all_preds))
    precision_macro = float(precision_score(all_labels, all_preds, average='macro', zero_division=0))
    recall_macro = float(recall_score(all_labels, all_preds, average='macro', zero_division=0))
    f1_macro = float(f1_score(all_labels, all_preds, average='macro', zero_division=0))

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    # 计算各类别召回率
    class_recalls = []
    for i in range(cm.shape[0]):
        if cm[i].sum() > 0:
            class_recalls.append(cm[i, i] / cm[i].sum())

    class_variance = np.var(class_recalls) if class_recalls else 0
    robustness = 1 / (1 + class_variance)

    # 打印分类报告
    print(f"\n{model_name} 分类报告:")
    print(classification_report(all_labels, all_preds, target_names=[f'类别{i}' for i in range(n_classes)]))

    # 打印混淆矩阵
    print(f"\n{model_name} 混淆矩阵:")
    print(cm)

    # 计算MSE（预测概率与one-hot的均方误差）
    all_probs_np = np.array(all_probs)
    all_labels_onehot = np.eye(n_classes)[all_labels]
    mse_value = float(np.mean((all_probs_np - all_labels_onehot) ** 2))

    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'mse': mse_value,
        'robustness': float(robustness),
        'class_variance': float(class_variance),
        'confusion_matrix': cm.tolist(),
        'class_recalls': [float(r) for r in class_recalls]
    }

    return metrics, all_labels, all_preds, all_probs


def train_cnn_lstm_xgboost(X_train, X_val, X_test, y_train, y_val, y_test, device, batch_size=None, model_type='cnn_lstm_attn'):
    """训练CNN+LSTM+XGBoost混合模型"""
    if model_type == 'cnn_lstm_attn':
        print("\n训练 CNN+LSTM+Attention+XGBoost 混合模型...")
        model_name = "cnn_lstm_attn_xgboost"
        feature_extractor_class = ModelCNNLSTMAttn
    else:
        print("\n训练 CNN+LSTM+XGBoost 混合模型...")
        model_name = "cnn_lstm_xgboost"
        feature_extractor_class = ModelCNNLSTM

    # 1. 训练CNN+LSTM作为特征提取器
    in_ch = X_train.shape[1]
    n_classes = 6

    feature_extractor = feature_extractor_class(in_ch, n_classes).to(device)
    effective_batch_size = batch_size if batch_size is not None else BATCH_SIZE

    train_loader = create_dataloader(X_train, y_train, effective_batch_size, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, effective_batch_size, shuffle=False)

    print("训练特征提取器...")
    opt_type = OPTIMIZER if OPTIMIZER in ('adamw', 'adam') else 'adamw'
    feature_extractor, feat_history = train_model_with_optimizer(
        feature_extractor, train_loader, val_loader, device,
        f"{model_name}_feature_extractor", n_classes, optimizer_type=opt_type
    )

    # 2. 提取特征
    print("提取特征...")
    feature_extractor.eval()

    def extract_features(X, y):
        features = []
        loader = create_dataloader(X, y, BATCH_SIZE, shuffle=False)

        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(device)
                if hasattr(feature_extractor, 'return_embed'):
                    _, features_batch, _ = feature_extractor(x_batch, return_embed=True)
                else:
                    _, features_batch, _ = feature_extractor(x_batch, return_embed=True)
                features.append(features_batch.cpu().numpy())

        return np.vstack(features)

    X_train_feat = extract_features(X_train, y_train)
    X_val_feat = extract_features(X_val, y_val)
    X_test_feat = extract_features(X_test, y_test)

    # 3. 训练XGBoost（使用类别权重处理不平衡）
    print("训练XGBoost分类器...")
    xgb_model = xgb.XGBClassifier(**XGBOOST_PARAMS)

    # 计算样本权重处理类别不平衡
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    print(f"XGBoost样本权重: min={sample_weights.min():.4f}, max={sample_weights.max():.4f}, "
          f"num_classes={len(np.unique(y_train))}")

    start_time = time.time()
    xgb_model.fit(
        X_train_feat, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val_feat, y_val)],
        verbose=False
    )
    best_iter = xgb_model.best_iteration + 1 if hasattr(xgb_model, 'best_iteration') and xgb_model.best_iteration else xgb_model.get_params()['n_estimators']
    # 计算验证准确率
    val_pred = xgb_model.predict(X_val_feat)
    val_acc = float(accuracy_score(y_val, val_pred))
    print(f"  XGBoost训练完成: best_iteration={best_iter}, val_acc={val_acc:.6f}")
    train_time = time.time() - start_time

    # 保存XGBoost模型
    save_model(xgb_model, f"{model_name}_xgboost")

    # 4. 评估
    y_pred_proba = xgb_model.predict_proba(X_test_feat)
    y_pred = y_pred_proba.argmax(axis=1)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred, average='macro', zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, average='macro', zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average='macro', zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    class_recalls = []
    for i in range(cm.shape[0]):
        if cm[i].sum() > 0:
            class_recalls.append(cm[i, i] / cm[i].sum())
    class_variance = np.var(class_recalls) if class_recalls else 0
    robustness = 1 / (1 + class_variance)

    # 计算MSE
    y_test_onehot = np.eye(6)[y_test]
    mse_value = float(np.mean((y_pred_proba - y_test_onehot) ** 2))

    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'mse': mse_value,
        'robustness': float(robustness),
        'class_variance': float(class_variance),
        'confusion_matrix': cm.tolist(),
        'train_seconds': train_time
    }

    return metrics, feat_history, xgb_model


def evaluate_best_weights_on_test_set(device, batch_size=None):
    """使用保存的最佳权重在测试集上评估四个模型"""
    print("\n" + "="*80)
    print("使用最佳权重在测试集上评估模型")
    print("="*80)

    # 加载数据
    X_train, X_val, X_test, y_train, y_val, y_test, n_classes = load_all_data()
    effective_batch_size = batch_size if batch_size is not None else BATCH_SIZE
    test_loader = create_dataloader(X_test, y_test, effective_batch_size, shuffle=False)

    results = {}

    # 查找所有 _best.pt 文件并评估
    best_files = list(MODEL_SAVE_DIR.glob("*_best.pt"))
    if not best_files:
        print("警告: 未找到 *_best.pt 文件")
        return results

    for best_path in best_files:
        model_display_name = best_path.stem.replace('_best', '')
        print(f"\n评估 {model_display_name} ...")

        # 确定模型类
        name_lower = model_display_name.lower()
        if 'cnn_lstm' in name_lower:
            if 'attn' in name_lower:
                model_class = ModelCNNLSTMAttn
            else:
                model_class = ModelCNNLSTM
        elif 'cnn' in name_lower:
            model_class = ModelCNN
        else:
            print(f"  跳过未知模型类型: {model_display_name}")
            continue

        model = model_class(in_ch=X_train.shape[1], n_classes=n_classes).to(device)
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        print(f"  权重文件: {best_path.name}")
        best_epoch = checkpoint.get('epoch', '未知')
        best_val_acc = checkpoint.get('metrics', {}).get('val_acc', '未知')
        print(f"  best epoch={best_epoch}, val_acc={best_val_acc}")

        metrics, _, _, _ = evaluate_model_with_confusion_matrix(
            model, test_loader, device, n_classes, model_display_name
        )
        results[model_display_name] = metrics

    return results


def main(device=None, batch_size=None):
    """主训练函数"""
    print("="*80)
    print("光伏故障检测模型训练 - 改进版本")
    print("="*80)
    print("数据来源: processed/train.csv, val.csv, test.csv")
    print("划分比例: 7:1.5:1.5 (时间序列)")
    print(f"优化器配置: {OPTIMIZER}")
    print(f"处理数据不平衡: 类别权重={USE_CLASS_WEIGHTS}, Focal Loss={USE_FOCAL_LOSS}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    print(f"使用设备: {device}")

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("\n加载数据...")
    X_train, X_val, X_test, y_train, y_val, y_test, n_classes = load_all_data()

    effective_batch_size = batch_size if batch_size is not None else BATCH_SIZE
    print(f"批处理大小: {effective_batch_size}")

    train_loader = create_dataloader(X_train, y_train, effective_batch_size, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, effective_batch_size, shuffle=False)
    test_loader = create_dataloader(X_test, y_test, effective_batch_size, shuffle=False)

    print(f"\n故障类别说明:")
    print("0: 正常运行（无故障）")
    print("1: 短路")
    print("2: 劣化")
    print("3: 开路")
    print("4: 部分阴影")
    print("5: 完全阴影")

    # 确定优化器类型（从配置读取）
    opt_type = OPTIMIZER if OPTIMIZER in ('adamw', 'adam') else 'adamw'
    opt_suffix = f"_{opt_type}" if opt_type == 'adam' else '_adamw'

    # 训练四种模型
    results = {}

    # 1. CNN模型
    print("\n" + "="*80)
    print(f"训练 CNN 模型 ({opt_type.upper()})")
    print("="*80)

    cnn_model = ModelCNN(in_ch=X_train.shape[1], n_classes=n_classes)
    start_time = time.time()
    cnn_model_trained, cnn_history = train_model_with_optimizer(
        cnn_model, train_loader, val_loader, device, "cnn", n_classes, optimizer_type=opt_type
    )
    cnn_time = time.time() - start_time

    cnn_metrics, _, _, _ = evaluate_model_with_confusion_matrix(
        cnn_model_trained, test_loader, device, n_classes, f"cnn{opt_suffix}"
    )
    cnn_metrics['train_seconds'] = cnn_time
    cnn_metrics['convergence'] = cnn_history
    results[f'cnn{opt_suffix}'] = cnn_metrics

    # 2. CNN+LSTM模型
    print("\n" + "="*80)
    print(f"训练 CNN+LSTM 模型 ({opt_type.upper()})")
    print("="*80)

    cnn_lstm_model = ModelCNNLSTM(in_ch=X_train.shape[1], n_classes=n_classes)
    start_time = time.time()
    cnn_lstm_model_trained, cnn_lstm_history = train_model_with_optimizer(
        cnn_lstm_model, train_loader, val_loader, device, "cnn_lstm", n_classes, optimizer_type=opt_type
    )
    cnn_lstm_time = time.time() - start_time

    cnn_lstm_metrics, _, _, _ = evaluate_model_with_confusion_matrix(
        cnn_lstm_model_trained, test_loader, device, n_classes, f"cnn_lstm{opt_suffix}"
    )
    cnn_lstm_metrics['train_seconds'] = cnn_lstm_time
    cnn_lstm_metrics['convergence'] = cnn_lstm_history
    results[f'cnn_lstm{opt_suffix}'] = cnn_lstm_metrics

    # 3. CNN+LSTM+XGBoost模型
    print("\n" + "="*80)
    print(f"训练 CNN+LSTM+XGBoost 模型 ({opt_type.upper()})")
    print("="*80)

    cnn_lstm_xgb_metrics, cnn_lstm_xgb_history, cnn_lstm_xgb_model = train_cnn_lstm_xgboost(
        X_train, X_val, X_test, y_train, y_val, y_test, device, effective_batch_size, model_type='cnn_lstm'
    )
    cnn_lstm_xgb_metrics['convergence'] = cnn_lstm_xgb_history if cnn_lstm_xgb_history else {}
    results['cnn_lstm_xgboost'] = cnn_lstm_xgb_metrics

    # 4. CNN+LSTM+Attention+XGBoost模型
    print("\n" + "="*80)
    print(f"训练 CNN+LSTM+Attention+XGBoost 模型 ({opt_type.upper()})")
    print("="*80)

    cnn_lstm_attn_xgb_metrics, cnn_lstm_attn_xgb_history, _ = train_cnn_lstm_xgboost(
        X_train, X_val, X_test, y_train, y_val, y_test, device, effective_batch_size, model_type='cnn_lstm_attn'
    )
    cnn_lstm_attn_xgb_metrics['convergence'] = cnn_lstm_attn_xgb_history if cnn_lstm_attn_xgb_history else {}
    results['cnn_lstm_attn_xgboost'] = cnn_lstm_attn_xgb_metrics

    # 保存结果
    print("\n" + "="*80)
    print("保存结果")
    print("="*80)

    output_data = {
        'dataset_info': {
            'total_samples': len(X_train) + len(X_val) + len(X_test),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'n_classes': n_classes,
            'split_ratio': '7:1.5:1.5',
            'split_method': 'time_series'
        },
        'models': results,
        'training_config': {
            'learning_rate': LEARNING_RATE,
            'batch_size': effective_batch_size,
            'epochs': EPOCHS,
            'optimizer': OPTIMIZER,
            'weight_decay': WEIGHT_DECAY,
            'use_class_weights': USE_CLASS_WEIGHTS,
            'use_focal_loss': USE_FOCAL_LOSS,
            'focal_gamma': FOCAL_GAMMA,
            'grad_clip_norm': GRAD_CLIP_NORM,
            'grad_clip_value': GRAD_CLIP_VALUE,
            'lr_scheduler': 'cosine_annealing',
            'lr_warmup_epochs': LR_WARMUP_EPOCHS
        }
    }

    results_file = OUT_DIR / "results_all.json"
    results_file.write_text(
        json.dumps(output_data, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )

    print(f"结果已保存到: {results_file}")

    # 打印简要对比
    print("\n" + "="*80)
    print("模型性能对比")
    print("="*80)
    print(f"{'模型':<30} {'准确率':<20} {'F1分数':<20} {'鲁棒性':<15} {'训练时间':<12}")
    print("-"*100)

    for model_name, metrics in results.items():
        acc = metrics.get('accuracy', 0)
        f1 = metrics.get('f1_macro', 0)
        robustness = metrics.get('robustness', 0)
        train_time = metrics.get('train_seconds', 0)
        print(f"{model_name:<30} {acc:<20.10f} {f1:<20.10f} {robustness:<15.10f} {train_time:<12.2f}")

    print("="*80)

    # 评估最佳权重
    print("\n评估保存的最佳权重...")
    best_results = evaluate_best_weights_on_test_set(device, effective_batch_size)

    print("\n最佳权重评估结果:")
    for model_name, metrics in best_results.items():
        print(f"{model_name}: 准确率={metrics.get('accuracy', 0):.4f}, F1={metrics.get('f1_macro', 0):.4f}")

    return results


if __name__ == "__main__":
    main()