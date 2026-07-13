"""概念向量MLP分类模型定义。

包含:
    - ConceptMLP: 基于形容词概念向量的MLP分类器
"""

import torch.nn as nn


class ConceptMLP(nn.Module):
    """
    基于概念向量的MLP分类器。

    接收形容词概念向量 (维度=形容词数量), 输出毒性二分类结果。
    结构: in_features -> hidden_features -> hidden_features//2 -> num_classes
    """

    def __init__(self, in_features, hidden_features=128, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_features, hidden_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_features // 2, num_classes),
        )

    def forward(self, x):
        """
        :param x: 概念向量, shape (batch_size, in_features)
        :return: logits, shape (batch_size, num_classes)
        """
        return self.classifier(x)
