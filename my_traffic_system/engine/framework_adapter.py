"""
框架适配层 -- 将 LibCity 框架的核心组件适配到 my_traffic_system 工程结构中。

本模块在被导入时会自动执行以下初始化：
1. 将仓库根目录加入 sys.path，确保 LibCity 子包可被正常导入
2. 将工作目录切换到仓库根目录（LibCity 依赖相对路径加载资源）
3. 定义运行时缓存和旧版缓存的根路径常量
4. 提供缓存目录同步工具函数
5. 从 LibCity 导入常用工具（ConfigParser、get_dataset 等）

缓存策略说明:
    - RUNTIME_CACHE_ROOT: 本项目的运行时缓存目录 (my_traffic_system/runtime_cache/)
    - LEGACY_CACHE_ROOT: 旧版 LibCity 的缓存目录 (libcity/cache/)
    - 当运行时缓存中缺少数据时，可从旧版缓存同步过来
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# ========== 路径常量定义 ==========

REPO_ROOT = Path(__file__).resolve().parents[2]          # 仓库根目录
SYSTEM_ROOT = REPO_ROOT / "my_traffic_system"            # 本项目根目录
RUNTIME_CACHE_ROOT = SYSTEM_ROOT / "runtime_cache"       # 运行时缓存目录
LEGACY_CACHE_ROOT = REPO_ROOT / "libcity" / "cache"      # 旧版 LibCity 缓存目录


def prepare_project_environment() -> None:
    """准备项目运行环境：将仓库根目录加入 sys.path 并切换工作目录。

    此函数在模块导入时自动调用，确保 LibCity 的子包能够被正确导入，
    同时让 LibCity 中基于相对路径的资源加载逻辑正常工作。
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    os.chdir(REPO_ROOT)


def ensure_runtime_cache_root() -> Path:
    """确保运行时缓存根目录存在，如不存在则递归创建。

    Returns:
        Path: 运行时缓存根目录路径。
    """
    RUNTIME_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return RUNTIME_CACHE_ROOT


def get_runtime_experiment_dir(exp_id: int | str) -> Path:
    """获取指定实验在运行时缓存中的目录路径。

    Args:
        exp_id: 实验 ID。

    Returns:
        Path: 运行时缓存中该实验的目录路径。
    """
    return ensure_runtime_cache_root() / str(exp_id)


def get_legacy_experiment_dir(exp_id: int | str) -> Path:
    """获取指定实验在旧版 LibCity 缓存中的目录路径。

    Args:
        exp_id: 实验 ID。

    Returns:
        Path: 旧版缓存中该实验的目录路径。
    """
    return LEGACY_CACHE_ROOT / str(exp_id)


def sync_legacy_directory_to_runtime(exp_id: int | str, relative_subdir: str) -> Path | None:
    """将旧版缓存中的指定子目录内容复制到运行时缓存中。

    用于兼容旧版 LibCity 产生的缓存文件。仅复制文件，不复制子目录。

    Args:
        exp_id: 实验 ID。
        relative_subdir: 相对于实验目录的子目录名（如 "evaluate_cache"）。

    Returns:
        Path | None: 目标目录路径；如果源目录不存在则返回 None。
    """
    source_dir = get_legacy_experiment_dir(exp_id) / relative_subdir
    if not source_dir.exists():
        return None

    target_dir = get_runtime_experiment_dir(exp_id) / relative_subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    for file_path in source_dir.glob("*"):
        if file_path.is_file():
            shutil.copy2(file_path, target_dir / file_path.name)
    return target_dir


# ========== 模块初始化：准备环境并导入 LibCity 核心组件 ==========

prepare_project_environment()

from libcity.config import ConfigParser  # noqa: E402
from libcity.data import get_dataset  # noqa: E402
from libcity.data.batch import Batch  # noqa: E402
from libcity.utils import get_logger, get_model, set_random_seed  # noqa: E402
