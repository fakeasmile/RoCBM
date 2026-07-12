"""RoBERTa + FNN 模型超参数配置。

所有训练超参数（学习率、批次大小、epoch数、dropout等）均在此文件中统一配置。
命令行仅指定数据集和运行模式。

配置项说明:
    - 数据路径: 数据集与模型的路径配置
    - 模型结构: RoBERTa 与 FNN 的结构参数
    - 训练超参数: 学习率、批次大小、epoch数、早停策略等
    - 随机种子: 可复现性配置
"""

from pathlib import Path


class RoBERTaConfig:
    """RoBERTa + FNN 模型的超参数配置类。"""

    # ================================================================
    # 数据路径
    # ================================================================
    base_path = Path(__file__).parent.parent
    raw_data_path = base_path / "data" / "raw"
    processed_path = base_path / "data" / "processed"
    model_path = base_path / "models" / "chinese-roberta-wwm-ext"
    experiment_path = base_path / "experiments"

    # 数据集名称 (TOXICN/COLD), 由命令行动态设置
    dataset_name = "TOXICN"

    # 原始数据路径 (动态生成, 由 update_RoBERTaConfig 设置)
    train_data_path = raw_data_path / "TOXICN" / "train.json"
    test_data_path = raw_data_path / "TOXICN" / "test.json"

    # ================================================================
    # RoBERTa 模型参数
    # ================================================================
    roberta_hidden_size = 768          # RoBERTa 输出向量维度
    max_length = 128                  # 最大序列长度
    freeze_roberta = False            # 是否冻结 RoBERTa 参数

    # ================================================================
    # FNN 模型结构
    # ================================================================
    hidden_dim = 256                  # FNN 第一层隐藏维度
    dropout_rate = 0.3                # Dropout 比率
    num_classes = 2                   # 分类数 (毒性二分类)

    # ================================================================
    # 训练超参数
    # ================================================================
    batch_size = 32                   # 批大小
    epochs = 10                       # 最大训练轮数
    roberta_lr = 2e-5                # RoBERTa 学习率
    fnn_lr = 1e-3                    # FNN 学习率

    # 学习率调度器 (CosineAnnealingLR)
    scheduler_T_max = epochs          # 余弦周期 (通常等于 epochs)

    # ================================================================
    # 早停策略
    # ================================================================
    patience = 5                      # 连续多少个epoch验证集F1未提升则早停

    # ================================================================
    # 随机种子
    # ================================================================
    seed = 42                         # 随机种子
    use_deterministic = False          # 是否启用确定性模式

    # ================================================================
    # 验证集划分
    # ================================================================
    val_ratio = 0.1                   # 从训练集中划分验证集的比例
