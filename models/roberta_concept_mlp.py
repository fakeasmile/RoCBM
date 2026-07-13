"""RoBERTa + 概念向量多任务学习模型定义。

包含:
    - ConceptProjection: 将RoBERTa的768维CLS向量投影到概念向量维度
    - RoBERTaConceptMLP: RoBERTa + 概念投影 + 多任务学习模型

架构说明:
    主任务: 分类 — RoBERTa CLS向量 → FNN → 毒性分类
    从任务: 概念对齐 — RoBERTa CLS向量 → 投影层 → 接近概念向量 (MSE)

    总损失 = cls_loss + alpha * concept_loss
"""

import torch
import torch.nn as nn
from transformers import BertModel

from models.roberta_fnn import FNNClassifier


class ConceptProjection(nn.Module):
    """概念投影层: 将RoBERTa的CLS向量 (768维) 投影到概念向量维度。

    结构: 768 → hidden_dim → concept_dim
    """

    def __init__(self, input_dim=768, hidden_dim=256, concept_dim=177, dropout_rate=0.3):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, concept_dim),
        )

    def forward(self, x):
        """
        :param x: CLS向量, shape (batch_size, input_dim)
        :return: 投影后的概念向量, shape (batch_size, concept_dim)
        """
        return self.projection(x)


class RoBERTaConceptMLP(nn.Module):
    """RoBERTa + 概念投影 + 多任务学习模型。

    主任务: 分类 — cls_output → dropout → FNN → 毒性分类
    从任务: 概念对齐 — cls_output → dropout → ConceptProjection → 接近概念向量

    总损失 = cls_loss + alpha * concept_loss
    """

    def __init__(self, roberta_model_dir, concept_dim=177, hidden_dim=256,
                 projection_hidden_dim=256, num_classes=2, dropout_rate=0.3,
                 freeze_roberta=False):
        """
        :param roberta_model_dir: RoBERTa模型目录路径
        :param concept_dim: 概念向量维度 (形容词数量)
        :param hidden_dim: FNN隐藏层维度
        :param projection_hidden_dim: 概念投影层隐藏维度
        :param num_classes: 分类数
        :param dropout_rate: Dropout比率
        :param freeze_roberta: 是否冻结RoBERTa参数
        """
        super().__init__()
        self.roberta = BertModel.from_pretrained(roberta_model_dir)
        self.dropout = nn.Dropout(dropout_rate)

        # 主任务: 分类器
        self.fnn = FNNClassifier(
            input_dim=768,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
        )

        # 从任务: 概念投影
        self.concept_projection = ConceptProjection(
            input_dim=768,
            hidden_dim=projection_hidden_dim,
            concept_dim=concept_dim,
            dropout_rate=dropout_rate,
        )

        if freeze_roberta:
            for param in self.roberta.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask):
        """前向传播，返回分类logits和投影后的概念向量。

        :param input_ids: shape (batch_size, seq_len)
        :param attention_mask: shape (batch_size, seq_len)
        :return: (logits, projected_concepts)
            - logits: 分类输出, shape (batch_size, num_classes)
            - projected_concepts: 投影概念向量, shape (batch_size, concept_dim)
        """
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        # 使用 [CLS] 位置的原始向量 (而非 pooler_output)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)

        # 主任务: 分类
        logits = self.fnn(cls_output)

        # 从任务: 概念对齐
        projected_concepts = self.concept_projection(cls_output)

        return logits, projected_concepts

    def predict(self, input_ids, attention_mask):
        """推理模式，仅返回分类logits。

        :param input_ids: shape (batch_size, seq_len)
        :param attention_mask: shape (batch_size, seq_len)
        :return: logits, shape (batch_size, num_classes)
        """
        logits, _ = self.forward(input_ids, attention_mask)
        return logits

    def extract_features(self, input_ids, attention_mask):
        """仅提取 RoBERTa CLS向量表示 (不经过FNN和投影层)。"""
        with torch.no_grad():
            outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]
