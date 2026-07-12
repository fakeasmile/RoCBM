"""随机种子与可复现性配置。

提供统一的随机种子设置,确保实验可复现。
设置 PyTorch、NumPy、Python random 的种子,并可选启用 CUDA 确定性模式。
"""

import os
import random

import numpy as np
import torch


def set_reproducibility(config):
    """设置全局随机种子和确定性模式。

    无论是否启用确定性模式,都会固定所有随机种子,保证实验可复现。
    确定性模式额外开启 cudnn.deterministic 和 deterministic_algorithms,
    这会增加计算开销但保证结果完全一致。

    :param config: 配置对象,需包含以下属性:
        - seed: 随机种子 (int)
        - use_deterministic: 是否启用确定性模式 (bool)
    """
    seed = getattr(config, 'seed', 42)
    use_deterministic = getattr(config, 'use_deterministic', True)

    # ===================== 环境变量: 必须在种子设置前配置 =====================
    if use_deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["PYTHONHASHSEED"] = str(seed)
    else:
        # 关闭确定性时清理环境变量,允许原生随机
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        os.environ.pop("PYTHONHASHSEED", None)
    # ====================================================================

    # 固定所有随机种子 (无论是否确定性模式都设置,保证基本可复现性)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # CUDA 确定性配置 (仅确定性模式开启, 因有额外计算开销)
    if use_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)