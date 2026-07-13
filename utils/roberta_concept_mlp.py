"""RoBERTa + 概念向量多任务学习训练与测试。

组合RoBERTa和概念向量MLP两种方式:
    - RoBERTa输出768维CLS向量, 通过概念投影层变换到概念向量维度
    - 使用多任务学习:
        主任务: 分类 — CLS向量 → FNN → 毒性分类
        从任务: 概念对齐 — CLS向量 → 投影层 → 接近概念向量 (MSE)
    - 总损失 = cls_loss + alpha * concept_loss

使用示例:
    # 1. 训练+测试
    python utils/roberta_concept_mlp.py --mode all --dataset_name TOXICN --model_name glm-4-9b-chat

    # 2. 仅训练
    python utils/roberta_concept_mlp.py --mode train --dataset_name TOXICN --model_name glm-4-9b-chat

    # 3. 仅测试模式 (必须指定实验时间戳)
    python utils/roberta_concept_mlp.py --mode test --dataset_name TOXICN --model_name glm-4-9b-chat --timestamp 20260415-085433

    # 4. 单条文本预测 (需指定实验时间戳加载已训练模型)
    python utils/roberta_concept_mlp.py --mode predict --text "这是一条测试文本" --dataset_name TOXICN --model_name glm-4-9b-chat --timestamp 20260415-085433

命令行参数说明:
    --mode              运行模式: all (训练+测试, 默认), train (仅训练), test (仅测试), predict (单条预测)
    --timestamp         测试/预测模式时的实验时间戳 (如: 20260415-085433)
    --dataset_name      数据集名称 (TOXICN/COLD), 必填
    --model_name        LLM模型名称, 必填
    --concept_type      概念向量类型: likert (默认) 或 binary
    --adjective_name    形容词词典文件名 (如toxic_adjectives_v2.csv)
    --concept_suffix    概念向量文件额外后缀 (如 _snr_weighted)
    --freeze_roberta    是否冻结RoBERTa参数
    --alpha             概念对齐损失权重 (默认使用配置文件中的值)

超参数配置:
    所有训练超参数（学习率、批次大小、epoch数、dropout等）均在 RoBERTa_Concept_config.py 中配置。
    测试模式强制使用实验目录的 config.json,忽略当前配置。

输出文件:
    实验目录结构 (experiments/<timestamp>/):
        ├── config.json              # 实验配置快照
        ├── best_model.pth           # 最佳模型权重 (RoBERTa + FNN + 投影层)
        ├── metrics.png              # 训练曲线图
        └── test_results/            # 测试结果目录 (仅 all/test 模式)
            ├── metrics.json         # 测试集评估指标
            ├── classification_report.txt  # 详细分类报告
            └── predictions.json     # 逐条预测结果

注意事项:
    1. 运行前需确保已生成概念向量文件 (使用scripts/generate_adjective_c_r_vllm.py)
    2. 测试模式必须指定有效的实验时间戳
"""

import argparse
import csv
import json
import sys
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torch.optim as optim
from transformers import BertTokenizer
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
from sklearn.model_selection import train_test_split
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from configs.RoBERTa_Concept_config import RoBERTaConceptConfig
from models.roberta_concept_mlp import RoBERTaConceptMLP

# 配置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'FangSong']


# ============================================================
# 数据集
# ============================================================
class TOXICNConceptDataset(Dataset):
    """TOXICN 数据集, 加载原始JSON数据并进行分词, 同时提供概念向量。"""

    def __init__(self, data_path: str, concept_path: str,
                 tokenizer: BertTokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # 加载原始文本数据
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        # 加载概念向量
        with open(concept_path, "r", encoding="utf-8") as f:
            concept_data = json.load(f)

        # 对齐数据: 确保文本内容一致
        assert len(self.data) == len(concept_data), \
            f"原始数据({len(self.data)})与概念向量({len(concept_data)})数量不一致"

        self.concept_vectors = []
        for i in range(len(self.data)):
            assert self.data[i]["content"] == concept_data[i]["content"], \
                f"第{i}条样本content不一致"
            self.concept_vectors.append(concept_data[i]["concept"])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["content"]
        label = item["toxic"]
        concept = self.concept_vectors[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "concept": torch.tensor(concept, dtype=torch.float32),
        }


# ============================================================
# 命令行参数解析
# ============================================================
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="RoBERTa + 概念向量多任务学习训练与测试流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 运行模式
    parser.add_argument(
        '--mode',
        type=str,
        choices=['all', 'train', 'test', 'predict'],
        default='all',
        help='运行模式: all (训练+测试, 默认), train (仅训练), test (仅测试), predict (单条预测)'
    )

    # 测试/预测模式必需参数
    parser.add_argument(
        '--timestamp',
        type=str,
        default=None,
        help='测试/预测模式时的实验时间戳 (如: 20260415-085433)'
    )

    # 数据集配置
    parser.add_argument(
        '--dataset_name',
        type=str,
        required=True,
        help='数据集名称 (TOXICN/COLD)'
    )
    parser.add_argument(
        '--model_name',
        type=str,
        required=True,
        help='LLM模型名称'
    )

    # 概念向量类型
    parser.add_argument(
        '--concept_type',
        type=str,
        default='likert',
        choices=['likert', 'binary'],
        help='概念向量类型: likert (相关度评分, 默认), binary (是否评分)'
    )

    # 形容词词典
    parser.add_argument(
        '--adjective_name',
        type=str,
        default=None,
        help='形容词词典文件名 (如toxic_adjectives_v2.csv), 默认使用RoBERTa_Concept_config.py中的adjective_path'
    )

    # 概念向量后缀
    parser.add_argument(
        '--concept_suffix',
        type=str,
        default=None,
        help='概念向量文件额外后缀 (如 _snr_weighted)'
    )

    # 是否冻结RoBERTa
    parser.add_argument(
        '--freeze_roberta',
        action='store_true',
        help='是否冻结RoBERTa参数 (仅训练FNN和投影层)'
    )

    # 多任务损失权重
    parser.add_argument(
        '--alpha',
        type=float,
        default=None,
        help='概念对齐损失权重 (默认使用配置文件中的值)'
    )

    # 单条预测文本
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='单条预测模式时的输入文本'
    )

    return parser.parse_args()


# ============================================================
# 更新配置
# ============================================================
def update_config(args):
    """基于命令行参数更新配置对象"""
    config = RoBERTaConceptConfig()

    # 数据集配置
    config.dataset_name = args.dataset_name
    config.model_name = args.model_name
    config.freeze_roberta = args.freeze_roberta

    # 形容词词典路径: 命令行指定 > 配置文件默认值
    if getattr(args, 'adjective_name', None) is not None:
        config.adjective_path = config.raw_data_path / "adjective" / args.adjective_name

    # 构建概念向量路径
    concept_type = getattr(args, 'concept_type', 'likert')
    adj_stem = config.adjective_path.stem  # e.g. toxic_adjectives_v1
    adj_version = adj_stem.replace("toxic_adjectives_", "")  # e.g. v1
    suffix = f"_{adj_version}"
    if concept_type == 'binary':
        suffix += '_binary'
    if getattr(args, 'concept_suffix', None):
        suffix += f"_{args.concept_suffix}"

    config.train_concept_path = (
        config.processed_path / config.dataset_name
        / config.model_name / f"concept_train_{config.model_name}{suffix}.json"
    )
    config.test_concept_path = (
        config.processed_path / config.dataset_name
        / config.model_name / f"concept_test_{config.model_name}{suffix}.json"
    )
    config.concept_type = concept_type

    # 原始数据路径
    config.train_data_path = config.raw_data_path / args.dataset_name / "train.json"
    config.test_data_path = config.raw_data_path / args.dataset_name / "test.json"

    # 检查数据文件是否存在
    if not config.train_data_path.exists():
        raise FileNotFoundError(f"训练数据不存在: {config.train_data_path}")
    if not config.test_data_path.exists():
        raise FileNotFoundError(f"测试数据不存在: {config.test_data_path}")
    if not config.train_concept_path.exists():
        raise FileNotFoundError(f"训练概念向量不存在: {config.train_concept_path}")
    if not config.test_concept_path.exists():
        raise FileNotFoundError(f"测试概念向量不存在: {config.test_concept_path}")

    # 多任务损失权重: 命令行指定 > 配置文件默认值
    if getattr(args, 'alpha', None) is not None:
        config.alpha = args.alpha

    return config


# ============================================================
# 绘制训练曲线图
# ============================================================
def plot_metrics(config, epochs, val_cls_losses, val_concept_losses, val_total_losses,
                 val_f1_scores, val_precisions, val_recalls,
                 test_f1_scores, test_losses):
    """绘制训练曲线图（三子图）。

    上图: 分类Loss + 概念Loss + 总Loss
    中图: Total Loss (Val + Test)
    下图: Score曲线 (Val F1, Val Precision, Val Recall, Test F1)
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # 上图: 分解Loss
    ax1.plot(epochs, val_cls_losses, color='tab:blue', label='Val Cls Loss')
    ax1.plot(epochs, val_concept_losses, color='tab:green', label='Val Concept Loss')
    ax1.plot(epochs, val_total_losses, color='tab:red', label='Val Total Loss')
    ax1.set_ylabel('Loss')
    ax1.legend(loc='upper right')
    ax1.set_title('RoBERTa-Concept-MLP Training Metrics')
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 中图: Total Loss (Val + Test)
    ax2.plot(epochs, val_total_losses, color='tab:red', label='Val Total Loss')
    ax2.plot(epochs, test_losses, color='tab:orange', linestyle='--', label='Test Total Loss')
    ax2.set_ylabel('Total Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.6)

    # 下图: Score
    ax3.plot(epochs, val_f1_scores, color='tab:blue', label='Val F1')
    ax3.plot(epochs, val_precisions, color='tab:green', linestyle='--', label='Val Precision')
    ax3.plot(epochs, val_recalls, color='tab:orange', linestyle=':', label='Val Recall')
    ax3.plot(epochs, test_f1_scores, color='tab:red', linestyle='-.', label='Test F1')
    ax3.set_xlabel('Epochs')
    ax3.set_ylabel('Score')
    ax3.legend(loc='lower right')
    ax3.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    save_path = config.experiment_path / "metrics.png"
    plt.savefig(save_path)
    print(f">>> 训练图表已保存至: {save_path}")
    plt.close()


# ============================================================
# 训练
# ============================================================
def train(config, train_loader, val_loader, test_loader, concept_dim):
    """训练 RoBERTa + 概念向量多任务学习模型。

    主任务: 分类 — CLS向量 → FNN → 毒性分类
    从任务: 概念对齐 — CLS向量 → 投影层 → 接近概念向量 (MSE)
    总损失 = cls_loss + alpha * concept_loss

    基于验证集F1进行早停和最佳模型选择，同时观察测试集F1但不参与模型筛选。

    :param config: RoBERTaConceptConfig 配置对象
    :param train_loader: 训练集 DataLoader
    :param val_loader: 验证集 DataLoader
    :param test_loader: 测试集 DataLoader
    :param concept_dim: 概念向量维度
    :return: 训练指标元组
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> 正在使用设备: {device}")

    # 初始化模型
    model = RoBERTaConceptMLP(
        roberta_model_dir=str(config.model_path),
        concept_dim=concept_dim,
        hidden_dim=config.hidden_dim,
        projection_hidden_dim=config.projection_hidden_dim,
        num_classes=config.num_classes,
        dropout_rate=config.dropout_rate,
        freeze_roberta=config.freeze_roberta,
    ).to(device)

    if config.freeze_roberta:
        print(">>> RoBERTa 参数已冻结, 仅训练 FNN + 投影层")
    else:
        print(">>> RoBERTa + FNN + 投影层 联合训练")

    print(f">>> 概念对齐损失权重 alpha = {config.alpha}")

    # 损失函数
    cls_criterion = nn.CrossEntropyLoss()
    concept_criterion = nn.MSELoss()

    # 优化器: RoBERTa 和 (FNN+投影层) 使用不同学习率
    if config.freeze_roberta:
        optimizer = optim.AdamW([
            {"params": model.fnn.parameters(), "lr": config.fnn_lr},
            {"params": model.concept_projection.parameters(), "lr": config.fnn_lr},
        ])
    else:
        optimizer = optim.AdamW([
            {"params": model.roberta.parameters(), "lr": config.roberta_lr},
            {"params": model.fnn.parameters(), "lr": config.fnn_lr},
            {"params": model.concept_projection.parameters(), "lr": config.fnn_lr},
        ])

    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    # 训练状态
    best_f1 = 0.0
    best_state_dict = None
    best_epoch = 0
    epochs_no_improve = 0

    # 指标记录
    epoch_list = []
    val_cls_loss_history = []
    val_concept_loss_history = []
    val_total_loss_history = []
    val_f1_history = []
    val_precision_history = []
    val_recall_history = []
    test_f1_history = []
    test_loss_history = []

    epoch_pbar = tqdm(range(config.epochs), desc="Training", unit="epoch")
    for epoch in epoch_pbar:
        # ========== 训练阶段 ==========
        model.train()
        train_pbar = tqdm(train_loader, desc=f"  Train", leave=False, unit="batch")
        for batch_data in train_pbar:
            input_ids = batch_data["input_ids"].to(device)
            attention_mask = batch_data["attention_mask"].to(device)
            labels = batch_data["label"].to(device)
            concepts = batch_data["concept"].to(device)

            optimizer.zero_grad()
            logits, projected_concepts = model(input_ids, attention_mask)

            # 主任务: 分类损失
            cls_loss = cls_criterion(logits, labels)
            # 从任务: 概念对齐损失 (MSE)
            concept_loss = concept_criterion(projected_concepts, concepts)
            # 总损失
            total_loss = cls_loss + config.alpha * concept_loss

            total_loss.backward()
            optimizer.step()

            train_pbar.set_postfix({
                "cls": f"{cls_loss.item():.4f}",
                "cpt": f"{concept_loss.item():.4f}",
                "total": f"{total_loss.item():.4f}",
            })

        # ========== 验证集评估 ==========
        model.eval()
        val_preds, val_labels_list = [], []
        total_val_cls_loss = 0.0
        total_val_concept_loss = 0.0
        total_val_total_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f"  Val  ", leave=False, unit="batch")
        with torch.no_grad():
            for batch_data in val_pbar:
                val_ids = batch_data["input_ids"].to(device)
                val_mask = batch_data["attention_mask"].to(device)
                val_y = batch_data["label"].to(device)
                val_concepts = batch_data["concept"].to(device)

                val_logits, val_projected = model(val_ids, val_mask)

                v_cls_loss = cls_criterion(val_logits, val_y)
                v_concept_loss = concept_criterion(val_projected, val_concepts)
                v_total_loss = v_cls_loss + config.alpha * v_concept_loss

                total_val_cls_loss += v_cls_loss.item()
                total_val_concept_loss += v_concept_loss.item()
                total_val_total_loss += v_total_loss.item()

                val_preds.extend(torch.argmax(val_logits, dim=1).cpu().numpy())
                val_labels_list.extend(val_y.cpu().numpy())

        avg_val_cls_loss = total_val_cls_loss / len(val_loader)
        avg_val_concept_loss = total_val_concept_loss / len(val_loader)
        avg_val_total_loss = total_val_total_loss / len(val_loader)
        val_f1 = f1_score(val_labels_list, val_preds, average='macro')
        val_p = precision_score(val_labels_list, val_preds, average='macro', zero_division=0)
        val_r = recall_score(val_labels_list, val_preds, average='macro', zero_division=0)

        # ========== 测试集评估（仅观察，不参与模型筛选）==========
        test_preds, test_labels_list = [], []
        total_test_loss = 0.0
        test_pbar = tqdm(test_loader, desc=f"  Test ", leave=False, unit="batch")
        with torch.no_grad():
            for batch_data in test_pbar:
                t_ids = batch_data["input_ids"].to(device)
                t_mask = batch_data["attention_mask"].to(device)
                t_y = batch_data["label"].to(device)
                t_concepts = batch_data["concept"].to(device)

                t_logits, t_projected = model(t_ids, t_mask)
                t_cls_loss = cls_criterion(t_logits, t_y)
                t_concept_loss = concept_criterion(t_projected, t_concepts)
                t_total_loss = t_cls_loss + config.alpha * t_concept_loss

                total_test_loss += t_total_loss.item()
                test_preds.extend(torch.argmax(t_logits, dim=1).cpu().numpy())
                test_labels_list.extend(t_y.cpu().numpy())

        avg_test_loss = total_test_loss / len(test_loader)
        test_f1 = f1_score(test_labels_list, test_preds, average='macro')

        # 记录指标
        epoch_list.append(epoch + 1)
        val_cls_loss_history.append(avg_val_cls_loss)
        val_concept_loss_history.append(avg_val_concept_loss)
        val_total_loss_history.append(avg_val_total_loss)
        val_f1_history.append(val_f1)
        val_precision_history.append(val_p)
        val_recall_history.append(val_r)
        test_f1_history.append(test_f1)
        test_loss_history.append(avg_test_loss)

        # 学习率调度
        scheduler.step()

        # 更新 epoch 进度条信息
        epoch_pbar.set_postfix({
            "val_f1": f"{val_f1:.4f}",
            "test_f1": f"{test_f1:.4f}",
            "best_f1": f"{best_f1:.4f}",
        })
        print(f"Epoch {epoch + 1}: \n>>>Val Cls Loss = {avg_val_cls_loss:.4f}, "
              f"\n>>>Val Concept Loss = {avg_val_concept_loss:.4f}, "
              f"\n>>>Val Total Loss = {avg_val_total_loss:.4f}, "
              f"\n>>>Val F1 = {val_f1:.4f}, Val P = {val_p:.4f}, Val R = {val_r:.4f}, "
              f"\n>>>Test Total Loss = {avg_test_loss:.4f}, Test F1 = {test_f1:.4f}")

        # ========== 最佳模型选择与早停 ==========
        if val_f1 > best_f1:
            improvement = val_f1 - best_f1
            best_f1 = val_f1
            best_state_dict = {
                "fnn": model.fnn.state_dict(),
                "roberta": model.roberta.state_dict(),
                "concept_projection": model.concept_projection.state_dict(),
            }
            best_epoch = epoch + 1
            epochs_no_improve = 0
            print(f">>> 发现更优模型 (Val F1: {val_f1:.4f}), 提升: {improvement:.4f}")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= config.patience:
            print(f">>> 早停触发: 验证集F1已连续 {config.patience} 个epoch未提升")
            break

    # 保存最佳模型
    if best_state_dict is not None:
        torch.save(best_state_dict, config.experiment_path / "best_model.pth")
        print(f">>> 最佳模型: Epoch {best_epoch}, Val F1: {best_f1:.4f}")

    return (epoch_list, val_cls_loss_history, val_concept_loss_history,
            val_total_loss_history, val_f1_history, val_precision_history,
            val_recall_history, test_f1_history, test_loss_history)


# ============================================================
# 加载模型
# ============================================================
def load_model_from_experiment(experiment_dir, device=None):
    """从实验目录加载已训练的模型。

    :param experiment_dir: 实验目录路径
    :param device: 计算设备
    :return: (model, tokenizer, saved_config)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 从实验目录加载训练时保存的配置
    with open(experiment_dir / "config.json", "r", encoding="utf-8") as f:
        saved_config = SimpleNamespace(**json.load(f))

    # 加载分词器
    tokenizer = BertTokenizer.from_pretrained(saved_config.model_path)

    # 初始化模型
    model = RoBERTaConceptMLP(
        roberta_model_dir=saved_config.model_path,
        concept_dim=saved_config.concept_dim,
        hidden_dim=saved_config.hidden_dim,
        projection_hidden_dim=saved_config.projection_hidden_dim,
        num_classes=saved_config.num_classes,
        dropout_rate=saved_config.dropout_rate,
        freeze_roberta=saved_config.freeze_roberta,
    ).to(device)

    # 加载权重
    checkpoint = torch.load(experiment_dir / "best_model.pth", map_location=device, weights_only=False)
    model.fnn.load_state_dict(checkpoint["fnn"])
    model.roberta.load_state_dict(checkpoint["roberta"])
    model.concept_projection.load_state_dict(checkpoint["concept_projection"])
    model.eval()

    return model, tokenizer, saved_config


# ============================================================
# 评估
# ============================================================
def evaluate(config, timestamp):
    """评估指定实验的最佳模型在测试集上的表现。

    从实验目录加载config.json恢复训练配置，加载最佳模型权重，
    在测试集上计算Precision/Recall/F1，并保存结果。

    :param config: RoBERTaConceptConfig 配置对象（用于获取base_path）
    :param timestamp: 实验时间戳
    """
    # 训练时experiment_path已含时间戳，测试时需要拼接
    if timestamp and config.experiment_path.name != timestamp:
        experiment_dir = config.experiment_path / timestamp
    else:
        experiment_dir = config.experiment_path
    if not experiment_dir.exists():
        raise FileNotFoundError(f"实验目录不存在: {experiment_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型、分词器和保存的配置
    model, tokenizer, saved_config = load_model_from_experiment(experiment_dir, device)

    # 恢复训练时的随机种子设置 (仅确定性模式时恢复, 非确定性模式保持原生随机)
    if getattr(saved_config, 'use_deterministic', False):
        from utils.seed import set_reproducibility
        set_reproducibility(saved_config)

    # 加载测试数据
    test_dataset = TOXICNConceptDataset(
        str(Path(saved_config.test_data_path)),
        str(Path(saved_config.test_concept_path)),
        tokenizer,
        max_length=saved_config.max_length,
    )
    test_loader = DataLoader(test_dataset, batch_size=int(saved_config.batch_size), shuffle=False)

    # 加载原始文本 (用于逐条保存预测结果)
    with open(saved_config.test_data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    contents = [item["content"] for item in raw_data]

    # 加载概念向量 (用于保存)
    with open(saved_config.test_concept_path, "r", encoding="utf-8") as f:
        concept_data = json.load(f)
    concept_vectors = [item["concept"] for item in concept_data]

    # 加载概念维度命名
    adjective_names = []
    adjective_chinese = []
    with open(saved_config.adjective_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            adjective_names.append(row[0])
            adjective_chinese.append(row[1] if len(row) > 1 else row[0])

    # 推理
    all_preds, all_labels, all_probs = [], [], []
    eval_pbar = tqdm(test_loader, desc="Evaluating", unit="batch")
    with torch.no_grad():
        for batch_data in eval_pbar:
            input_ids = batch_data["input_ids"].to(device)
            attention_mask = batch_data["attention_mask"].to(device)
            labels = batch_data["label"]

            logits = model.predict(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    # 计算指标
    f1 = f1_score(all_labels, all_preds, average='macro')
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    report = classification_report(all_labels, all_preds, target_names=["Non-Toxic", "Toxic"])

    # 输出到控制台
    print("\n" + "=" * 30)
    print("  RoBERTa-Concept-MLP 测试集评估结果")
    print("=" * 30)
    print(f"精确率 (Precision - Macro): {precision:.4f}")
    print(f"召回率 (Recall - Macro):    {recall:.4f}")
    print(f"F1 分数 (F1 Score - Macro): {f1:.4f}")
    print("-" * 30)
    print(report)
    print("=" * 30)

    # 持久化保存结果
    test_results_dir = experiment_dir / "test_results"
    test_results_dir.mkdir(parents=True, exist_ok=True)

    # 保存评估指标 JSON
    with open(test_results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "precision_macro": round(precision, 4),
            "recall_macro": round(recall, 4),
            "f1_macro": round(f1, 4),
        }, f, indent=2, ensure_ascii=False)

    # 保存分类报告 TXT
    with open(test_results_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("RoBERTa-Concept-MLP 测试集评估结果\n")
        f.write("=" * 30 + "\n")
        f.write(f"精确率 (Precision - Macro): {precision:.4f}\n")
        f.write(f"召回率 (Recall - Macro):    {recall:.4f}\n")
        f.write(f"F1 分数 (F1 Score - Macro): {f1:.4f}\n")
        f.write("-" * 30 + "\n")
        f.write("详细分类报告:\n")
        f.write(report)
        f.write("\n" + "=" * 30 + "\n")

    # 保存逐条预测结果 JSON
    label_names = ["Non-Toxic", "Toxic"]
    predictions = []
    for i in range(len(all_preds)):
        predictions.append({
            "index": i,
            "content": contents[i],
            "true_label": int(all_labels[i]),
            "true_label_name": label_names[int(all_labels[i])],
            "pred_label": int(all_preds[i]),
            "pred_label_name": label_names[int(all_preds[i])],
            "correct": bool(all_preds[i] == all_labels[i]),
            "probabilities": {
                "non_toxic": round(float(all_probs[i][0]), 4),
                "toxic": round(float(all_probs[i][1]), 4)
            },
            "concept_vector": [round(float(v), 4) for v in concept_vectors[i]],
        })
    with open(test_results_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)


# ============================================================
# 单条文本预测
# ============================================================
def predict_single(text, config, timestamp):
    """对单条文本进行毒性预测。

    :param text: 输入文本
    :param config: RoBERTaConceptConfig 配置对象
    :param timestamp: 实验时间戳
    :return: dict 预测结果
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 定位实验目录
    if timestamp and config.experiment_path.name != timestamp:
        experiment_dir = config.experiment_path / timestamp
    else:
        experiment_dir = config.experiment_path
    if not experiment_dir.exists():
        raise FileNotFoundError(f"实验目录不存在: {experiment_dir}")

    # 加载模型和分词器
    model, tokenizer, saved_config = load_model_from_experiment(experiment_dir, device)

    # 确保推理模式
    model.eval()

    # 分词
    encoding = tokenizer(
        text,
        max_length=saved_config.max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # 推理
    with torch.no_grad():
        logits = model.predict(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)
        pred_label = logits.argmax(dim=1).item()

    # 提取 CLS 向量表示
    features = model.extract_features(input_ids, attention_mask)

    label_map = {0: "非毒性", 1: "毒性"}

    result = {
        "text": text,
        "pred_label": pred_label,
        "pred_label_desc": label_map.get(pred_label, "未知"),
        "prob_non_toxic": probs[0][0].item(),
        "prob_toxic": probs[0][1].item(),
        "feature_vector_shape": list(features.shape),
    }

    return result


# ============================================================
# 主函数
# ============================================================
def main():
    """参数加载逻辑：训练模式基于RoBERTa_Concept_config.py，使用命令行参数更新配置，并保存到config.json中
    测试模式从实验目录的config.json中加载参数配置
    """
    args = parse_args()

    if args.mode in ['all', 'train']:
        # 获取完整参数配置
        config = update_config(args)

        # 生成时间戳并创建实验目录
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        experiment_dir = config.experiment_path / timestamp
        experiment_dir.mkdir(parents=True, exist_ok=True)
        config.experiment_path = experiment_dir

        # 是否启用确定性模式
        if config.use_deterministic:
            from utils.seed import set_reproducibility
            set_reproducibility(config)
            print(">>> 已启用确定性模式 (Reproducibility Enabled)")
        else:
            print(">>> 已禁用确定性模式 (Randomness Enabled), 结果将不可复现")

        # 加载分词器
        tokenizer = BertTokenizer.from_pretrained(str(config.model_path))

        # 加载数据
        train_dataset = TOXICNConceptDataset(
            str(config.train_data_path), str(config.train_concept_path),
            tokenizer, max_length=config.max_length
        )
        test_dataset = TOXICNConceptDataset(
            str(config.test_data_path), str(config.test_concept_path),
            tokenizer, max_length=config.max_length
        )

        # 推断概念向量维度
        concept_dim = train_dataset[0]["concept"].shape[0]
        config.concept_dim = concept_dim
        print(f">>> 概念向量维度: {concept_dim}")

        # 从训练集中划分验证集 (分层抽样)
        train_indices = np.arange(len(train_dataset))
        train_idx, val_idx = train_test_split(
            train_indices,
            test_size=config.val_ratio,
            stratify=[train_dataset.data[i]["toxic"] for i in range(len(train_dataset))],
            random_state=config.seed,
        )

        train_subset = torch.utils.data.Subset(train_dataset, train_idx)
        val_subset = torch.utils.data.Subset(train_dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=config.batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=config.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

        print(f">>> 训练集: {len(train_subset)}, 验证集: {len(val_subset)}, 测试集: {len(test_dataset)}")

        # 保存完整配置到config.json (在concept_dim推断之后)
        config_dict = {
            # 实验元信息
            "timestamp": timestamp,
            "experiment_path": str(config.experiment_path),
            "concept_type": getattr(args, 'concept_type', 'likert'),
            "concept_suffix": getattr(args, 'concept_suffix', None),

            # 数据路径
            "dataset_name": config.dataset_name,
            "model_name": config.model_name,
            "train_data_path": str(config.train_data_path),
            "test_data_path": str(config.test_data_path),
            "train_concept_path": str(config.train_concept_path),
            "test_concept_path": str(config.test_concept_path),
            "adjective_path": str(config.adjective_path),
            "model_path": str(config.model_path),

            # 随机种子
            "seed": config.seed,
            "use_deterministic": config.use_deterministic,

            # RoBERTa 参数
            "roberta_hidden_size": config.roberta_hidden_size,
            "max_length": config.max_length,
            "freeze_roberta": config.freeze_roberta,

            # FNN 模型结构
            "hidden_dim": config.hidden_dim,
            "dropout_rate": config.dropout_rate,
            "num_classes": config.num_classes,

            # 概念投影层结构
            "projection_hidden_dim": config.projection_hidden_dim,
            "concept_dim": config.concept_dim,

            # 多任务学习参数
            "alpha": config.alpha,

            # 训练超参数
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "roberta_lr": config.roberta_lr,
            "fnn_lr": config.fnn_lr,
            "scheduler_T_max": config.scheduler_T_max,

            # 早停
            "patience": config.patience,

            # 验证集
            "val_ratio": config.val_ratio,
        }
        with open(experiment_dir / "config.json", 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        print(f">>> 配置文件已保存至: {experiment_dir / 'config.json'}\n")

        # 训练并获取指标
        metrics = train(config, train_loader, val_loader, test_loader, concept_dim)

        # 绘制训练曲线图
        plot_metrics(config, *metrics)

        # all模式下执行测试
        if args.mode == 'all':
            evaluate(config, timestamp)

    elif args.mode == 'test':
        if not args.timestamp:
            print("错误: 测试模式必须指定 --timestamp")
            sys.exit(1)
        config = RoBERTaConceptConfig()
        config.dataset_name = args.dataset_name
        config.model_name = args.model_name
        config.test_data_path = config.raw_data_path / args.dataset_name / "test.json"
        evaluate(config, args.timestamp)

    elif args.mode == 'predict':
        if not args.timestamp:
            print("错误: 预测模式必须指定 --timestamp")
            sys.exit(1)
        if not args.text:
            print("错误: 预测模式必须指定 --text")
            sys.exit(1)
        config = RoBERTaConceptConfig()
        config.dataset_name = args.dataset_name
        config.model_name = args.model_name
        config.test_data_path = config.raw_data_path / args.dataset_name / "test.json"

        result = predict_single(args.text, config, args.timestamp)
        print("\n" + "=" * 50)
        print("单条文本预测")
        print("=" * 50)
        print(f"输入文本: {result['text']}")
        print(f"预测标签: {result['pred_label']} ({result['pred_label_desc']})")
        print(f"非毒性概率: {result['prob_non_toxic']:.4f}")
        print(f"毒性概率:   {result['prob_toxic']:.4f}")
        print(f"向量维度:   {result['feature_vector_shape']}")


if __name__ == '__main__':
    main()
