"""RoBERTa + 概念向量多任务学习模型的超参数配置。

所有训练超参数（学习率、批次大小、epoch数、dropout等）均在此文件中统一配置。
命令行仅指定数据集、LLM模型名称和运行模式。

配置项说明:
    - 数据路径: 数据集、概念向量、形容词词典与模型的路径配置
    - 模型结构: RoBERTa、FNN、概念投影层的结构参数
    - 多任务学习: 概念对齐损失权重 alpha
    - 训练超参数: 学习率、批次大小、epoch数、早停策略等
    - 随机种子: 可复现性配置
"""

from pathlib import Path


class RoBERTaConceptConfig:
    """RoBERTa + 概念向量多任务学习模型的超参数配置类。"""

    # ================================================================
    # 数据路径
    # ================================================================
    base_path = Path(__file__).parent.parent
    raw_data_path = base_path / "data" / "raw"
    processed_path = base_path / "data" / "processed"
    model_path = base_path / "models" / "chinese-roberta-wwm-ext"
    experiment_path = base_path / "experiments"

    # 形容词词典路径 (默认 v1 版本, 可由命令行 --adjective_name 覆盖)
    adjective_path = raw_data_path / "adjective" / "toxic_adjectives_v1.csv"

    # 数据集名称和LLM模型名称 (由命令行 --dataset_name / --model_name 设置, 无默认值)
    dataset_name = None
    model_name = None

    # 原始数据路径 (由 update_RoBERTaConceptConfig 根据命令行参数动态生成)
    train_data_path = None
    test_data_path = None

    # 概念向量路径 (由 update_RoBERTaConceptConfig 根据命令行参数动态生成)
    train_concept_path = None
    test_concept_path = None

    # 概念向量类型: likert (相关度评分) 或 binary (是否评分, 由命令行 --concept_type 设置)
    concept_type = "likert"

    # ================================================================
    # RoBERTa 模型参数
    # ================================================================
    roberta_hidden_size = 768          # RoBERTa 输出向量维度
    max_length = 128                   # 最大序列长度
    freeze_roberta = False             # 是否冻结 RoBERTa 参数

    # ================================================================
    # FNN 分类器结构
    # ================================================================
    hidden_dim = 256                   # FNN 第一层隐藏维度
    dropout_rate = 0.3                 # Dropout 比率
    num_classes = 2                    # 分类数 (毒性二分类)

    # ================================================================
    # 概念投影层结构
    # ================================================================
    projection_hidden_dim = 256         # 概念投影层隐藏维度
    # concept_dim 由数据自动推断, 无需手动设置

    # ================================================================
    # 多任务学习参数
    # ================================================================
    alpha = 0.5                        # 概念对齐损失权重
                                       # total_loss = cls_loss + alpha * concept_loss

    # ================================================================
    # 训练超参数
    # ================================================================
    batch_size = 32                    # 批大小
    epochs = 10                        # 最大训练轮数
    roberta_lr = 2e-5                  # RoBERTa 学习率
    fnn_lr = 1e-3                     # FNN + 投影层 学习率

    # 学习率调度器 (CosineAnnealingLR)
    scheduler_T_max = epochs           # 余弦周期 (通常等于 epochs)

    # ================================================================
    # 早停策略
    # ================================================================
    patience = 5                       # 连续多少个epoch验证集F1未提升则早停

    # ================================================================
    # 随机种子
    # ================================================================
    seed = 42                          # 随机种子
    use_deterministic = False          # 是否启用确定性模式

    # ================================================================
    # 验证集划分
    # ================================================================
    val_ratio = 0.1                    # 从训练集中划分验证集的比例
