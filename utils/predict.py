"""RoBERTa+FNN训练与测试。

整合训练和测试功能,实现训练完成后自动测试的流水线。
超参数统一在 RoBERTa_config.py 中配置,命令行仅指定数据集和模式。

使用示例:
    # 1. 训练+测试
    python utils/predict.py --mode all --dataset_name TOXICN

    # 2. 仅训练
    python utils/predict.py --mode train --dataset_name TOXICN

    # 3. 仅测试模式 (必须指定实验时间戳)
    python utils/predict.py --mode test --dataset_name TOXICN --timestamp 20260415-085433

    # 4. 单条文本预测 (需指定实验时间戳加载已训练模型)
    python utils/predict.py --mode predict --text "这是一条测试文本" --timestamp 20260415-085433

命令行参数说明:
    --mode              运行模式: all (训练+测试, 默认), train (仅训练), test (仅测试), predict (单条预测)
    --timestamp         测试/预测模式时的实验时间戳 (如: 20260415-085433)
    --dataset_name      数据集名称 (TOXICN/COLD), 必填
    --text              单条预测模式时的输入文本
    --freeze_roberta    是否冻结RoBERTa参数

超参数配置:
    所有训练超参数（学习率、批次大小、epoch数、dropout等）均在 RoBERTa_config.py 中配置。
    测试模式强制使用实验目录的 config.json,忽略当前配置。

输出文件:
    实验目录结构 (experiments/<timestamp>/):
        ├── config.json              # 实验配置快照
        ├── best_model.pth           # 最佳模型权重 (FNN + RoBERTa)
        ├── metrics.png              # 训练曲线图
        └── test_results/            # 测试结果目录 (仅 all/test 模式)
            ├── metrics.json         # 测试集评估指标
            ├── classification_report.txt  # 详细分类报告
            └── predictions.json     # 逐条预测结果
"""

import argparse
import json
import sys
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
from transformers import BertModel, BertTokenizer
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
from sklearn.model_selection import train_test_split
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from configs.RoBERTa_config import RoBERTaConfig

# 配置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'FangSong']


# ============================================================
# 数据集
# ============================================================
class TOXICNDataset(Dataset):
    """TOXICN 数据集, 加载原始JSON数据并进行分词。"""

    def __init__(self, data_path: str, tokenizer: BertTokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["content"]
        label = item["toxic"]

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
        }


# ============================================================
# FNN 模型
# ============================================================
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


# ============================================================
# RoBERTa + FNN 组合模型
# ============================================================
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


# ============================================================
# 命令行参数解析
# ============================================================
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="RoBERTa + FNN 训练与测试统一流水线",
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

    # 单条预测文本
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='单条预测模式时的输入文本'
    )

    # 是否冻结RoBERTa
    parser.add_argument(
        '--freeze_roberta',
        action='store_true',
        help='是否冻结RoBERTa参数 (仅训练FNN)'
    )

    return parser.parse_args()


# ============================================================
# 更新配置
# ============================================================
def update_RoBERTaConfig(args):
    """基于命令行参数更新配置对象"""
    config = RoBERTaConfig()

    # 数据集配置
    config.dataset_name = args.dataset_name
    config.freeze_roberta = args.freeze_roberta

    # 动态生成依赖 dataset_name 的路径
    config.train_data_path = config.raw_data_path / args.dataset_name / "train.json"
    config.test_data_path = config.raw_data_path / args.dataset_name / "test.json"

    # 检查数据文件是否存在
    if not config.train_data_path.exists():
        raise FileNotFoundError(f"训练数据不存在: {config.train_data_path}")
    if not config.test_data_path.exists():
        raise FileNotFoundError(f"测试数据不存在: {config.test_data_path}")

    return config


# ============================================================
# 训练曲线绘图
# ============================================================
def plot_metrics(config, epochs, val_losses, val_f1_scores, val_precisions, val_recalls,
                 test_f1_scores, test_losses):
    """绘制训练曲线图（上下双子图）。

    上图: Loss曲线（Val Loss + Test Loss）
    下图: Score曲线（Val F1, Val Precision, Val Recall, Test F1）

    :param config: RoBERTaConfig 配置对象
    :param epochs: 轮次列表
    :param val_losses: 验证集损失列表
    :param val_f1_scores: 验证集F1列表
    :param val_precisions: 验证集精确率列表
    :param val_recalls: 验证集召回率列表
    :param test_f1_scores: 测试集F1列表
    :param test_losses: 测试集损失列表
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # 上图: Loss
    ax1.plot(epochs, val_losses, color='tab:red', label='Val Loss')
    ax1.plot(epochs, test_losses, color='tab:orange', linestyle='--', label='Test Loss')
    ax1.set_ylabel('Loss')
    ax1.legend(loc='upper right')
    ax1.set_title('RoBERTa+FNN Training Metrics')
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 下图: Score
    ax2.plot(epochs, val_f1_scores, color='tab:blue', label='Val F1')
    ax2.plot(epochs, val_precisions, color='tab:green', linestyle='--', label='Val Precision')
    ax2.plot(epochs, val_recalls, color='tab:orange', linestyle=':', label='Val Recall')
    ax2.plot(epochs, test_f1_scores, color='tab:red', linestyle='-.', label='Test F1')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Score')
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    save_path = config.experiment_path / "metrics.png"
    plt.savefig(save_path)
    print(f">>> 训练图表已保存至: {save_path}")
    plt.close()


# ============================================================
# 训练
# ============================================================
def train(config, train_loader, val_loader, test_loader, tokenizer):
    """训练 RoBERTa+FNN 模型。

    基于验证集F1进行早停和最佳模型选择，同时观察测试集F1但不参与模型筛选。

    :param config: RoBERTaConfig 配置对象
    :param train_loader: 训练集 DataLoader
    :param val_loader: 验证集 DataLoader
    :param test_loader: 测试集 DataLoader
    :param tokenizer: 分词器 (用于提取原始文本)
    :return: (epoch_list, val_loss_history, val_f1_history, val_precision_history,
             val_recall_history, test_f1_history, test_loss_history)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> 正在使用设备: {device}")

    # 初始化模型
    model = RoBERTaFNN(
        roberta_model_dir=str(config.model_path),
        hidden_dim=config.hidden_dim,
        num_classes=config.num_classes,
        dropout_rate=config.dropout_rate,
        freeze_roberta=config.freeze_roberta,
    ).to(device)

    if config.freeze_roberta:
        print(">>> RoBERTa 参数已冻结, 仅训练 FNN")
    else:
        print(">>> RoBERTa + FNN 联合训练")

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器: RoBERTa 和 FNN 使用不同学习率
    # 冻结 RoBERTa 时仅优化 FNN 参数
    if config.freeze_roberta:
        optimizer = optim.AdamW([
            {"params": model.fnn.parameters(), "lr": config.fnn_lr},
        ])
    else:
        optimizer = optim.AdamW([
            {"params": model.roberta.parameters(), "lr": config.roberta_lr},
            {"params": model.fnn.parameters(), "lr": config.fnn_lr},
        ])

    # 学习率调度器: 各参数组独立 CosineAnnealingLR
    # 注意: OneCycleLR 使用单一 max_lr 会覆盖不同参数组的学习率设置,
    # 导致 RoBERTa 学习率被拉到 1e-3 (远超安全范围), 造成训练崩溃
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    # 训练状态
    best_f1 = 0.0
    best_state_dict = None
    best_epoch = 0
    epochs_no_improve = 0

    # 指标记录
    epoch_list = []
    val_loss_history = []
    val_f1_history = []
    val_precision_history = []
    val_recall_history = []
    test_f1_history = []
    test_loss_history = []

    epoch_pbar = tqdm(range(config.epochs), desc="Training", unit="epoch")
    for epoch in epoch_pbar:
        # ========== 训练阶段 ==========
        model.train()
        train_loss_sum = 0.0
        train_loss_count = 0
        train_pbar = tqdm(train_loader, desc=f"  Train", leave=False, unit="batch")
        for batch_data in train_pbar:
            input_ids = batch_data["input_ids"].to(device)
            attention_mask = batch_data["attention_mask"].to(device)
            labels = batch_data["label"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_loss_count += 1
            train_pbar.set_postfix(loss=f"{loss.item():.4f}")

        # ========== 验证集评估 ==========
        model.eval()
        val_preds, val_labels_list = [], []
        total_val_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f"  Val  ", leave=False, unit="batch")
        with torch.no_grad():
            for batch_data in val_pbar:
                val_ids = batch_data["input_ids"].to(device)
                val_mask = batch_data["attention_mask"].to(device)
                val_y = batch_data["label"].to(device)

                val_outputs = model(val_ids, val_mask)
                v_loss = criterion(val_outputs, val_y)

                total_val_loss += v_loss.item()
                val_preds.extend(torch.argmax(val_outputs, dim=1).cpu().numpy())
                val_labels_list.extend(val_y.cpu().numpy())
                val_pbar.set_postfix(loss=f"{v_loss.item():.4f}")

        avg_val_loss = total_val_loss / len(val_loader)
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

                t_outputs = model(t_ids, t_mask)
                t_loss = criterion(t_outputs, t_y)

                total_test_loss += t_loss.item()
                test_preds.extend(torch.argmax(t_outputs, dim=1).cpu().numpy())
                test_labels_list.extend(t_y.cpu().numpy())
                test_pbar.set_postfix(loss=f"{t_loss.item():.4f}")

        avg_test_loss = total_test_loss / len(test_loader)
        test_f1 = f1_score(test_labels_list, test_preds, average='macro')

        # 记录指标
        epoch_list.append(epoch + 1)
        val_loss_history.append(avg_val_loss)
        val_f1_history.append(val_f1)
        val_precision_history.append(val_p)
        val_recall_history.append(val_r)
        test_f1_history.append(test_f1)
        test_loss_history.append(avg_test_loss)

        # 学习率调度 (CosineAnnealingLR 按 epoch 调度)
        scheduler.step()

        # 更新 epoch 进度条信息
        epoch_pbar.set_postfix({
            "val_f1": f"{val_f1:.4f}",
            "test_f1": f"{test_f1:.4f}",
            "best_f1": f"{best_f1:.4f}",
        })
        print(f"Epoch {epoch + 1}: \n>>>Val Loss = {avg_val_loss:.4f}, \n>>>Val F1 = {val_f1:.4f}, "
              f"\n>>>Val P = {val_p:.4f}, \n>>>Val R = {val_r:.4f}, "
              f"\n>>>Test Loss = {avg_test_loss:.4f}, \n>>>Test F1 = {test_f1:.4f}")

        # ========== 最佳模型选择与早停 ==========
        if val_f1 > best_f1:
            improvement = val_f1 - best_f1
            best_f1 = val_f1
            # 保存 FNN 权重 + RoBERTa 权重
            best_state_dict = {
                "fnn": model.fnn.state_dict(),
                "roberta": model.roberta.state_dict(),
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

    return (epoch_list, val_loss_history, val_f1_history, val_precision_history,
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
    model = RoBERTaFNN(
        roberta_model_dir=saved_config.model_path,
        hidden_dim=saved_config.hidden_dim,
        num_classes=saved_config.num_classes,
        dropout_rate=saved_config.dropout_rate,
        freeze_roberta=saved_config.freeze_roberta,
    ).to(device)

    # 加载权重
    checkpoint = torch.load(experiment_dir / "best_model.pth", map_location=device, weights_only=False)
    model.fnn.load_state_dict(checkpoint["fnn"])
    model.roberta.load_state_dict(checkpoint["roberta"])
    model.eval()

    return model, tokenizer, saved_config


# ============================================================
# 评估
# ============================================================
def evaluate(config, timestamp):
    """评估指定实验的最佳模型在测试集上的表现。

    从实验目录加载config.json恢复训练配置，加载最佳模型权重，
    在测试集上计算Precision/Recall/F1，并保存结果。

    :param config: RoBERTaConfig 配置对象（用于获取base_path）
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

    # 加载模型、分词器和保存的配置 (内部只读取一次 config.json)
    model, tokenizer, saved_config = load_model_from_experiment(experiment_dir, device)

    # 恢复训练时的随机种子设置，确保可复现性
    if getattr(saved_config, 'use_deterministic', False):
        from utils.seed import set_reproducibility
        set_reproducibility(saved_config)

    # 加载测试数据
    test_dataset = TOXICNDataset(
        str(Path(saved_config.test_data_path)),
        tokenizer,
        max_length=saved_config.max_length,
    )
    test_loader = DataLoader(test_dataset, batch_size=int(saved_config.batch_size), shuffle=False)

    # 加载原始文本 (用于逐条保存预测结果)
    with open(saved_config.test_data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    contents = [item["content"] for item in raw_data]

    # 推理
    all_preds, all_labels, all_probs = [], [], []
    eval_pbar = tqdm(test_loader, desc="Evaluating", unit="batch")
    with torch.no_grad():
        for batch_data in eval_pbar:
            input_ids = batch_data["input_ids"].to(device)
            attention_mask = batch_data["attention_mask"].to(device)
            labels = batch_data["label"]

            outputs = model(input_ids, attention_mask)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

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
    print("  RoBERTa+FNN 测试集评估结果")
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
        f.write("RoBERTa+FNN 测试集评估结果\n")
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
        })
    with open(test_results_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)


# ============================================================
# 单条文本预测
# ============================================================
def predict_single(text, config, timestamp):
    """对单条文本进行毒性预测。

    :param text: 输入文本
    :param config: RoBERTaConfig 配置对象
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

    # 确保推理模式 (关闭 Dropout / BatchNorm)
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

    # 统一通过 model.forward() 推理 (保证 Dropout 一致性)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)
        pred_label = logits.argmax(dim=1).item()

    # 提取 CLS 向量表示 (用于结果展示)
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
    """
    参数加载逻辑：训练模式基于RoBERTa_config.py，使用命令行参数更新配置，并保存到config.json中
    测试模式从实验目录的config.json中加载参数配置
    """
    args = parse_args()

    if args.mode in ['all', 'train']:
        # 获取完整参数配置
        config = update_RoBERTaConfig(args)

        # 生成时间戳并创建实验目录
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        experiment_dir = config.experiment_path / timestamp
        experiment_dir.mkdir(parents=True, exist_ok=True)
        config.experiment_path = experiment_dir

        # 保存完整配置到config.json
        config_dict = {
            # 实验元信息
            "timestamp": timestamp,
            "experiment_path": str(config.experiment_path),
            "dataset_name": config.dataset_name,

            # 数据路径
            "train_data_path": str(config.train_data_path),
            "test_data_path": str(config.test_data_path),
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
        train_dataset = TOXICNDataset(
            str(config.train_data_path), tokenizer, max_length=config.max_length
        )
        test_dataset = TOXICNDataset(
            str(config.test_data_path), tokenizer, max_length=config.max_length
        )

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

        # 训练并获取指标
        metrics = train(config, train_loader, val_loader, test_loader, tokenizer)

        # 绘制训练曲线图
        plot_metrics(config, *metrics)

        # all模式下执行测试
        if args.mode == 'all':
            evaluate(config, timestamp)

    elif args.mode == 'test':
        if not args.timestamp:
            print("错误: 测试模式必须指定 --timestamp")
            sys.exit(1)
        config = RoBERTaConfig()
        config.dataset_name = args.dataset_name
        config.test_data_path = config.raw_data_path / args.dataset_name / "test.json"
        evaluate(config, args.timestamp)

    elif args.mode == 'predict':
        if not args.timestamp:
            print("错误: 预测模式必须指定 --timestamp")
            sys.exit(1)
        if not args.text:
            print("错误: 预测模式必须指定 --text")
            sys.exit(1)
        config = RoBERTaConfig()
        config.dataset_name = args.dataset_name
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
