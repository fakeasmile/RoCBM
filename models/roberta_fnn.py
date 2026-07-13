"""RoBERTa + FNN 模型定义。

包含:
    - FNNClassifier: 前馈神经网络分类器
    - RoBERTaFNN: RoBERTa + FNN 组合模型
"""

import torch
import torch.nn as nn
from transformers import BertModel


class FNNClassifier(nn.Module):
    """
    前馈神经网络分类器。
    接收 RoBERTa 的 [CLS] 向量 (768维), 输出毒性二分类结果。

    结构: 768 -> hidden_dim -> hidden_dim//2 -> num_classes
    """

    def __init__(self, input_dim=768, hidden_dim=256, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        """
        :param x: RoBERTa 池化输出, shape (batch_size, input_dim)
        :return: logits, shape (batch_size, num_classes)
        """
        return self.classifier(x)


class RoBERTaFNN(nn.Module):
    """
    RoBERTa + FNN 组合模型。
    - RoBERTa 负责提取文本向量表示
    - FNN 负责基于向量进行分类
    """

    def __init__(self, roberta_model_dir, hidden_dim=256, num_classes=2,
                 dropout_rate=0.3, freeze_roberta=False):
        super().__init__()
        self.roberta = BertModel.from_pretrained(roberta_model_dir)
        self.dropout = nn.Dropout(dropout_rate)
        self.fnn = FNNClassifier(
            input_dim=768,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
        )

        if freeze_roberta:
            for param in self.roberta.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask):
        """
        :param input_ids: shape (batch_size, seq_len)
        :param attention_mask: shape (batch_size, seq_len)
        :return: logits, shape (batch_size, num_classes)
        """
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        # 使用 [CLS] 位置的原始向量 (而非 pooler_output)
        # pooler_output = tanh(linear(CLS)), 预训练未微调时值趋于饱和, 区分度低
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.fnn(cls_output)
        return logits

    def extract_features(self, input_ids, attention_mask):
        """仅提取 RoBERTa 向量表示 (不经过 FNN)。"""
        with torch.no_grad():
            outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]
