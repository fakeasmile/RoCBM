"""概念向量MLP分类模型的超参数配置。

所有训练超参数（学习率、批次大小、epoch数、dropout等）均在此文件中统一配置。
命令行仅指定数据集、LLM模型名称和运行模式。

配置项说明:
    - 数据路径: 数据集、概念向量与形容词词典的路径配置
    - 模型结构: MLP 的结构参数
    - 训练超参数: 学习率、批次大小、epoch数、早停策略等
    - 随机种子: 可复现性配置
"""

from pathlib import Path


class MLPConfig:
    """概念向量MLP分类模型的超参数配置类。"""

    # ================================================================
    # 数据路径
    # ================================================================
    base_path = Path(__file__).parent.parent
    raw_data_path = base_path / "data" / "raw"
    processed_path = base_path / "data" / "processed"
    experiment_path = base_path / "experiments"

    # 形容词词典路径 (默认 v1 版本, 可由命令行 --adjective_name 覆盖)
    adjective_path = raw_data_path / "adjective" / "toxic_adjectives_v1.csv"

    # 数据集名称和LLM模型名称 (由命令行 --dataset_name / --model_name 设置, 无默认值)
    dataset_name = None
    model_name = None

    # 概念向量路径 (由 update_MLPConfig 根据命令行参数动态生成, 无默认值)
    train_concept_path = None
    test_concept_path = None

    # 概念向量类型: likert (相关度评分) 或 binary (是否评分, 由命令行 --concept_type 设置)
    concept_type = "likert"

    # ================================================================
    # MLP 模型结构
    # ================================================================
    hidden_features = 128               # 隐藏层特征维度
    dropout_rate = 0.3                  # Dropout 比率
    num_classes = 2                     # 分类数 (毒性二分类)

    # ================================================================
    # 训练超参数
    # ================================================================
    batch_size = 64                     # 批大小
    epochs = 50                         # 最大训练轮数
    max_lr = 1e-3                       # OneCycleLR 最大学习率
    pct_start = 0.3                     # 预热阶段占比
    anneal_strategy = "cos"            # 退火策略
    div_factor = 25.0                   # 初始学习率 = max_lr / div_factor
    final_div_factor = 1e4              # 最终学习率 = max_lr / final_div_factor

    # ================================================================
    # 早停策略
    # ================================================================
    patience = 10                       # 连续多少个epoch验证集F1未提升则早停

    # ================================================================
    # 随机种子
    # ================================================================
    seed = 42                           # 随机种子
    use_deterministic = False            # 是否启用确定性模式

    # ================================================================
    # 验证集划分
    # ================================================================
    val_ratio = 0.1                     # 从训练集中划分验证集的比例
