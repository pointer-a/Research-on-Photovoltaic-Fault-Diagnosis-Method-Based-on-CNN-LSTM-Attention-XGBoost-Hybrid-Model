"""
models.py
光伏故障检测 - Conv1d 模型（恢复已验证的架构）
输入: [batch, features=5]，在 forward 内 unsqueeze 为 [batch, 5, 1]
"""

import torch
import torch.nn as nn
from config import CNN_CHANNELS, DROPOUT, HIDDEN_LSTM


class ConvBlock(nn.Module):
    """卷积块: Conv1d + BatchNorm + GELU"""
    def __init__(self, c_in: int, c_out: int, k: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2)
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# ====================== 模型1: 纯 CNN ======================
class ModelCNN(nn.Module):
    """3层 Conv1d + 全局池化 + 分类头"""
    def __init__(self, in_ch: int, n_classes: int):
        super().__init__()
        channels = CNN_CHANNELS  # [32, 32, 32]
        layers = []
        c = in_ch
        for co in channels:
            layers.append(ConvBlock(c, co))
            c = co
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(c, n_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(-1)          # [batch, features, 1]
        h = self.backbone(x)
        h = self.pool(h).squeeze(-1)  # [batch, channels]
        return self.head(h)


# ====================== 模型2: CNN + LSTM ======================
class ModelCNNLSTM(nn.Module):
    """Conv1d + 双向LSTM + 分类头"""
    def __init__(self, in_ch: int, n_classes: int, hidden: int = HIDDEN_LSTM):
        super().__init__()
        self.conv = ConvBlock(in_ch, CNN_CHANNELS[0])
        self.lstm = nn.LSTM(
            input_size=CNN_CHANNELS[0],
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )
        self.head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(hidden * 2, n_classes)
        )

    def forward(self, x, return_embed=False):
        x = x.unsqueeze(-1)          # [batch, features, 1]
        h = self.conv(x)             # [batch, C, 1]
        h = h.transpose(1, 2)        # [batch, 1, C]
        out, _ = self.lstm(h)        # [batch, 1, 2*hidden]
        z = out[:, -1, :]            # [batch, 2*hidden]
        if return_embed:
            return self.head(z), z, None
        return self.head(z)


# ====================== 模型3: CNN + LSTM + Attention ======================
class TemporalAttention(nn.Module):
    """时间注意力"""
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Linear(dim, dim, bias=False)
        self.u = nn.Linear(dim, 1, bias=False)

    def forward(self, h):
        u = torch.tanh(self.w(h))
        scores = self.u(u).squeeze(-1)
        w = torch.softmax(scores, dim=1)
        ctx = torch.sum(h * w.unsqueeze(-1), dim=1)
        return ctx, w


class ModelCNNLSTMAttn(nn.Module):
    """Conv1d + 双向LSTM + 注意力 + 分类头"""
    def __init__(self, in_ch: int, n_classes: int, hidden: int = HIDDEN_LSTM):
        super().__init__()
        self.conv = ConvBlock(in_ch, CNN_CHANNELS[0])
        self.lstm = nn.LSTM(
            input_size=CNN_CHANNELS[0],
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.attn = TemporalAttention(hidden * 2)
        self.head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(hidden * 2, n_classes)
        )

    def forward(self, x, return_embed=False):
        x = x.unsqueeze(-1)          # [batch, features, 1]
        h = self.conv(x)             # [batch, C, 1]
        h = h.transpose(1, 2)        # [batch, 1, C]
        out, _ = self.lstm(h)        # [batch, 1, 2*hidden]
        ctx, attn_w = self.attn(out) # [batch, 2*hidden]
        logits = self.head(ctx)
        if return_embed:
            return logits, ctx, attn_w
        return logits


# ====================== 模型构建函数 ======================
def build_model(name: str, in_ch: int, n_classes: int):
    name = name.lower().strip()
    if name == "cnn":
        return ModelCNN(in_ch, n_classes)
    elif name == "cnn_lstm":
        return ModelCNNLSTM(in_ch, n_classes)
    elif name == "cnn_lstm_attn" or name == "cnn+lstm+attention":
        return ModelCNNLSTMAttn(in_ch, n_classes)
    else:
        raise ValueError(f"未知模型名称: {name}")


# ====================== XGBoost 参数 ======================
XGBOOST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 3,
    'learning_rate': 0.03,
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'min_child_weight': 10,
    'reg_lambda': 5.0,
    'reg_alpha': 2.0,
    'random_state': 42,
    'n_jobs': -1,
    'eval_metric': 'mlogloss',
    'tree_method': 'hist'
}


# ====================== MODEL_PARAMS ======================
MODEL_PARAMS = {
    'cnn': {
        'filters': CNN_CHANNELS,
        'dropout_rate': DROPOUT,
        'learning_rate': 0.0005,
        'batch_size': 256,
        'epochs': 20
    },
    'cnn_lstm': {
        'filters': CNN_CHANNELS,
        'lstm_units': HIDDEN_LSTM,
        'dropout_rate': DROPOUT,
        'learning_rate': 0.0005,
        'batch_size': 256,
        'epochs': 20
    },
    'cnn_lstm_attn': {
        'filters': CNN_CHANNELS,
        'lstm_units': HIDDEN_LSTM,
        'attention_units': HIDDEN_LSTM * 2,
        'dropout_rate': DROPOUT,
        'learning_rate': 0.0005,
        'batch_size': 256,
        'epochs': 20
    },
    'cnn_lstm_xgboost': {
        'nn_params': {
            'filters': CNN_CHANNELS,
            'lstm_units': HIDDEN_LSTM,
            'dropout_rate': DROPOUT
        },
        'xgb_params': XGBOOST_PARAMS
    },
    'cnn_lstm_attn_xgboost': {
        'nn_params': {
            'filters': CNN_CHANNELS,
            'lstm_units': HIDDEN_LSTM,
            'attention_units': HIDDEN_LSTM * 2,
            'dropout_rate': DROPOUT
        },
        'xgb_params': XGBOOST_PARAMS
    }
}
