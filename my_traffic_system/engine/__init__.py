"""
my_traffic_system.engine -- 训练引擎子包。

本包负责将底层 LibCity 框架的组件（配置解析、数据加载、模型/执行器加载等）
适配并暴露给上层训练脚本使用。

主要模块:
    - framework_adapter: 路径准备、缓存管理、LibCity 核心组件的导入适配
    - training_backend: 模型和执行器的动态加载与实例化
"""

from typing import Any

import numpy as np

from .framework_adapter import (
    Batch,               # 数据批次容器
    ConfigParser,        # LibCity 配置解析器
    LEGACY_CACHE_ROOT,   # 旧版 libcity/cache 缓存目录
    REPO_ROOT,           # 仓库根目录
    RUNTIME_CACHE_ROOT,  # 运行时缓存根目录
    SYSTEM_ROOT,         # my_traffic_system 目录
    get_dataset,         # 数据集加载函数
    get_logger,          # 日志获取函数
    get_model,           # 模型获取函数（备用）
    set_random_seed,     # 随机种子设置函数
)
from .training_backend import load_executor_instance, load_model_instance


def safe_float(value: Any, default: float = 0.0) -> float:
    """安全转浮点数，NaN/Inf 或类型错误返回默认值。"""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if np.isfinite(parsed) else default


def safe_int(value: Any, default: int = 0) -> int:
    """安全转整数，转换失败返回默认值。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


__all__ = [
    "Batch",
    "ConfigParser",
    "LEGACY_CACHE_ROOT",
    "REPO_ROOT",
    "RUNTIME_CACHE_ROOT",
    "SYSTEM_ROOT",
    "get_dataset",
    "get_logger",
    "get_model",
    "load_executor_instance",
    "load_model_instance",
    "safe_float",
    "safe_int",
    "set_random_seed",
]
