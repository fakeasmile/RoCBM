"""随机种子与可复现性配置。

提供统一的随机种子设置,确保实验可复现。
设置 PyTorch、NumPy、Python random 的种子,并可选启用 CUDA 确定性模式。

行为说明:
    - 确定性模式 (use_deterministic=True):
        固定所有随机种子 + 开启 CUDA 确定性, 保证所有超参数相同时结果完全一致。
    - 非确定性模式 (use_deterministic=False):
        不设置任何种子, 关闭 CUDA 确定性, 允许原生随机, 行为就像从未调用过此函数。
"""

import os
import random

import numpy as np
import torch


def set_reproducibility(config):
    """设置全局随机种子和确定性模式。

    确定性模式: 固定所有随机种子 + 开启 CUDA 确定性, 保证结果完全可复现。
    非确定性模式: 不设置任何种子, 关闭 CUDA 确定性, 允许原生随机行为。

    :param config: 配置对象,需包含以下属性:
        - seed: 随机种子 (int)
        - use_deterministic: 是否启用确定性模式 (bool)
    """
    seed = getattr(config, 'seed', 42)
    use_deterministic = getattr(config, 'use_deterministic', True)

    if use_deterministic:
        # ===================== 环境变量: 必须在种子设置前配置 =====================
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["PYTHONHASHSEED"] = str(seed)

        # 固定所有随机种子
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        # CUDA 确定性配置 (会增加计算开销, 但保证结果完全一致)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    else:
        # 清理环境变量, 允许原生随机
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        os.environ.pop("PYTHONHASHSEED", None)

        # 关闭 CUDA 确定性, 允许非确定性算法以获得更好性能
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)
