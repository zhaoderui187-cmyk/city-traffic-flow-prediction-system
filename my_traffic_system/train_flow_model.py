"""
交通流量预测模型的训练入口脚本。

本模块提供了一套完整的命令行训练流程，包括：
- 应用 NumPy 兼容性补丁（适配旧版 numpy API）
- 安装 Ray 轻量桩模块（当系统未安装 Ray 时避免导入报错）
- 解析命令行参数，构建训练配置
- 加载数据集、模型、执行器并执行训练与评估
- 将训练产物（权重文件、配置快照）导出到指定路径

典型用法:
    python -m my_traffic_system.train_flow_model --model AGCRN --dataset PEMSD4
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import numpy as np

# 项目根目录：my_traffic_system 的上一级
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def apply_numpy_compat_patches() -> Dict[str, str]:
    """为 NumPy 添加向后兼容的类型别名。

    在较新版本的 NumPy 中移除了 np.float、np.int 等别名，
    本函数将它们重新映射为 Python 内置类型，避免旧代码导入时报错。

    Returns:
        Dict[str, str]: 实际被补丁的别名名称到目标类型名称的映射。
    """
    patched: Dict[str, str] = {}
    alias_map = {
        "float": float,
        "int": int,
        "bool": bool,
        "complex": complex,
        "object": object,
        "long": int,  # np.long 在旧版中等价于 int
    }
    for alias_name, target in alias_map.items():
        if alias_name not in np.__dict__:
            setattr(np, alias_name, target)
            patched[alias_name] = target.__name__
    return patched


def install_ray_stub_if_needed() -> bool:
    """当系统未安装 Ray 时，注入一个轻量级的桩模块。

    桩模块仅提供 ray.tune.checkpoint_dir 和 ray.tune.report 两个最小接口，
    用于在不进行超参数搜索的普通训练场景下避免 ImportError。

    Returns:
        bool: True 表示注入了桩模块，False 表示 Ray 已安装无需处理。
    """
    try:
        import ray  # noqa: F401
        return False
    except ModuleNotFoundError:
        # 创建 ray.tune 子模块桩
        tune_module = types.ModuleType("ray.tune")

        @contextmanager
        def checkpoint_dir(step: int | None = None):
            """模拟 ray.tune.checkpoint_dir，返回一个临时目录。"""
            directory = tempfile.mkdtemp(prefix=f"ray-checkpoint-{step or 'step'}-")
            yield directory

        def report(**_: Any) -> None:
            """模拟 ray.tune.report，空实现。"""
            return None

        tune_module.checkpoint_dir = checkpoint_dir
        tune_module.report = report

        ray_module = types.ModuleType("ray")
        ray_module.tune = tune_module

        # 将桩模块注册到 sys.modules，使后续 import ray 正常工作
        sys.modules["ray"] = ray_module
        sys.modules["ray.tune"] = tune_module
        return True


# 模块加载时立即应用补丁和桩模块，确保后续导入链不会出错
NUMPY_PATCHES = apply_numpy_compat_patches()
RAY_STUBBED = install_ray_stub_if_needed()

# 补丁完成后，再从 engine 子包导入项目内部依赖
from my_traffic_system.engine import (
    ConfigParser,
    LEGACY_CACHE_ROOT,
    REPO_ROOT,
    RUNTIME_CACHE_ROOT,
    get_dataset,
    load_executor_instance,
    load_model_instance,
    set_random_seed,
)
from my_traffic_system.engine.framework_adapter import sync_legacy_directory_to_runtime

# 模块级日志器，用于训练过程中的信息输出
LOGGER = logging.getLogger("my_traffic_system.train_flow_model")
if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def str2bool(value: str | bool) -> bool:
    """将字符串或布尔值转换为布尔类型。

    用于 argparse 中处理命令行布尔参数，支持多种常见的真值表示。

    Args:
        value: 输入值，可以是布尔类型或表示布尔的字符串。

    Returns:
        bool: 转换后的布尔值。

    Raises:
        argparse.ArgumentTypeError: 当输入字符串无法识别为布尔值时抛出。
    """
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value.")


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。

    定义训练流程所需的所有命令行参数，包括模型名称、数据集、
    训练超参数、GPU 配置、输入/输出窗口长度等。

    Returns:
        argparse.ArgumentParser: 配置好的参数解析器实例。
    """
    parser = argparse.ArgumentParser(
        description="Train a traffic flow prediction model for this project using the local training pipeline.",
    )
    parser.add_argument("--task", default="traffic_state_pred", help="Training task name.")
    parser.add_argument("--model", default="AGCRN", help="Model name. Default is AGCRN for flow prediction.")
    parser.add_argument("--dataset", default="PEMSD4", help="Dataset name under raw_data/.")
    parser.add_argument("--config_file", default=None, help="Optional JSON config override file.")
    parser.add_argument("--saved_model", type=str2bool, default=True, help="Whether to save the trained model.")
    parser.add_argument("--train", type=str2bool, default=True, help="Whether to train before evaluation.")
    parser.add_argument("--gpu", type=str2bool, default=False, help="Whether to use GPU.")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU id when gpu=true.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    parser.add_argument("--max_epoch", type=int, default=30, help="Maximum training epochs.")
    parser.add_argument("--learning_rate", type=float, default=None, help="Optional learning rate override.")
    parser.add_argument("--train_rate", type=float, default=None, help="Optional training split ratio override.")
    parser.add_argument("--eval_rate", type=float, default=None, help="Optional validation split ratio override.")
    parser.add_argument("--input_window", type=int, default=12, help="Input window length.")
    parser.add_argument("--output_window", type=int, default=12, help="Output window length.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--exp_id", type=int, default=None, help="Optional experiment id.")
    parser.add_argument(
        "--export_weights_path",
        default=None,
        help="Optional stable path to copy the trained weight file to after training.",
    )
    parser.add_argument(
        "--cache_dataset",
        type=str2bool,
        default=False,
        help="Whether to cache processed dataset artifacts.",
    )
    parser.add_argument(
        "--pad_with_last_sample",
        type=str2bool,
        default=True,
        help="Whether to pad the final batch with the last sample.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only verify config and dataset/model loading without starting training.",
    )
    return parser


def build_other_args(args: argparse.Namespace) -> Dict[str, Any]:
    """从命令行参数中提取额外配置项，组成字典供 ConfigParser 使用。

    将 argparse 解析结果中的可选覆盖参数（如学习率、训练/验证集比例等）
    与必要参数合并为一个字典。仅当用户显式指定了可选参数时才将其加入字典。

    Args:
        args: 命令行解析后的参数命名空间。

    Returns:
        Dict[str, Any]: 包含训练配置的字典。
    """
    other_args: Dict[str, Any] = {
        "gpu": args.gpu,
        "gpu_id": args.gpu_id,
        "batch_size": args.batch_size,
        "max_epoch": args.max_epoch,
        "cache_dataset": args.cache_dataset,
        "pad_with_last_sample": args.pad_with_last_sample,
        "input_window": args.input_window,
        "output_window": args.output_window,
        "seed": args.seed,
    }
    if args.exp_id is not None:
        other_args["exp_id"] = args.exp_id
    if args.learning_rate is not None:
        other_args["learning_rate"] = args.learning_rate
    if args.train_rate is not None:
        other_args["train_rate"] = args.train_rate
    if args.eval_rate is not None:
        other_args["eval_rate"] = args.eval_rate
    return other_args
def export_artifacts_if_requested(
    args: argparse.Namespace,
    model_cache_file: str,
    config: ConfigParser,
    logger,
) -> tuple[Optional[str], Optional[str]]:
    """将训练产物导出到用户指定的稳定路径。

    当用户通过 --export_weights_path 指定了导出路径时，
    将模型权重文件复制到该路径，并同时导出一份配置快照 JSON 文件。

    Args:
        args: 命令行参数命名空间。
        model_cache_file: 模型权重的缓存文件路径。
        config: 训练配置解析器实例。
        logger: 日志记录器。

    Returns:
        tuple: (导出的权重路径, 导出的配置路径)，如果未指定导出路径则返回 (None, None)。
    """
    if not args.export_weights_path:
        return None, None

    export_weights_path = Path(args.export_weights_path)
    if not export_weights_path.is_absolute():
        export_weights_path = (REPO_ROOT / export_weights_path).resolve()
    export_weights_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_cache_file, export_weights_path)
    logger.info("Copied trained weights to %s", export_weights_path)

    exported_config_path = export_weights_path.with_suffix(".json")
    exported_config_path.write_text(
        json.dumps(config.config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info("Saved config snapshot to %s", exported_config_path)
    return str(export_weights_path), str(exported_config_path)


def build_runtime_model_cache_path(exp_id: int, model_name: str, dataset_name: str) -> Path:
    """构建模型缓存文件的运行时路径。

    路径格式: runtime_cache/<exp_id>/model_cache/<model_name>_<dataset_name>.m

    Args:
        exp_id: 实验 ID。
        model_name: 模型名称。
        dataset_name: 数据集名称。

    Returns:
        Path: 模型缓存文件的完整路径（目录会被自动创建）。
    """
    cache_path = RUNTIME_CACHE_ROOT / str(exp_id) / "model_cache" / f"{model_name}_{dataset_name}.m"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    return cache_path


def resolve_existing_model_cache(exp_id: int, model_name: str, dataset_name: str) -> Path:
    """查找已有的模型缓存文件，优先使用运行时缓存，回退到旧版缓存。

    如果运行时缓存目录中不存在对应文件，则尝试从旧版 libcity/cache 目录中
    复制过来。如果两者都不存在，返回运行时路径（调用方应检查 .exists()）。

    Args:
        exp_id: 实验 ID。
        model_name: 模型名称。
        dataset_name: 数据集名称。

    Returns:
        Path: 模型缓存文件路径。
    """
    runtime_path = build_runtime_model_cache_path(exp_id, model_name, dataset_name)
    if runtime_path.exists():
        return runtime_path

    legacy_path = LEGACY_CACHE_ROOT / str(exp_id) / "model_cache" / f"{model_name}_{dataset_name}.m"
    if legacy_path.exists():
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy_path, runtime_path)
        return runtime_path
    return runtime_path


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    """执行完整的训练与评估流程。

    流程概览：
    1. 构建配置 → 加载数据集 → 加载模型
    2. 若为 dry_run 模式，仅验证配置和数据加载后返回
    3. 执行训练（或从缓存加载已训练模型）
    4. 导出模型产物（如用户指定）
    5. 在测试集上评估并返回结果

    Args:
        args: 命令行参数命名空间。

    Returns:
        Dict[str, Any]: 包含实验 ID、模型名、数据集名、测试结果等信息的字典。
    """
    other_args = build_other_args(args)
    config = ConfigParser(
        task=args.task,
        model=args.model,
        dataset=args.dataset,
        config_file=args.config_file,
        saved_model=args.saved_model,
        train=args.train,
        other_args=other_args,
    )

    exp_id = config.get("exp_id", None)
    if exp_id is None:
        exp_id = int(random.SystemRandom().random() * 100000)  # 生成随机实验 ID
        config["exp_id"] = exp_id

    logger = LOGGER
    if NUMPY_PATCHES:
        logger.info("Applied NumPy compatibility patches: %s", NUMPY_PATCHES)
    if RAY_STUBBED:
        logger.info("Ray is not installed. A lightweight compatibility stub was injected for non-hyper-tuning runs.")
    logger.info(
        "Starting training launcher with task=%s model=%s dataset=%s exp_id=%s",
        args.task,
        args.model,
        args.dataset,
        exp_id,
    )
    logger.info("Resolved training config: %s", config.config)

    set_random_seed(config.get("seed", 0))

    dataset = get_dataset(config)
    train_data, valid_data, test_data = dataset.get_data()
    data_feature = dataset.get_data_feature()
    logger.info(
        "Dataset loaded: num_nodes=%s feature_dim=%s output_dim=%s train_batches=%s valid_batches=%s test_batches=%s",
        data_feature.get("num_nodes"),
        data_feature.get("feature_dim"),
        data_feature.get("output_dim"),
        len(train_data),
        len(valid_data),
        len(test_data),
    )

    model = load_model_instance(config, data_feature)
    logger.info("Model loaded: %s", model.__class__.__name__)

    # dry_run 模式：仅验证配置和数据/模型加载，不启动训练
    if args.dry_run:
        logger.info("Dry run completed successfully. Training was not started.")
        return {
            "exp_id": exp_id,
            "model": args.model,
            "dataset": args.dataset,
            "dry_run": True,
            "num_nodes": data_feature.get("num_nodes"),
            "feature_dim": data_feature.get("feature_dim"),
            "output_dim": data_feature.get("output_dim"),
        }

    executor = load_executor_instance(config, model, data_feature)
    model_cache_path = build_runtime_model_cache_path(exp_id, args.model, args.dataset)

    # 训练模式：执行训练并保存模型；评估模式：加载已有权重
    if args.train:
        logger.info("Training started.")
        executor.train(train_data, valid_data)
        if args.saved_model:
            executor.save_model(str(model_cache_path))
            logger.info("Model saved to %s", model_cache_path)
    else:
        cache_path = resolve_existing_model_cache(exp_id, args.model, args.dataset)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Requested evaluation-only mode, but no cached model was found at {cache_path.resolve()}."
            )
        logger.info("Loading cached model from %s", cache_path)
        executor.load_model(str(cache_path))

    exported_weights_path, exported_config_path = export_artifacts_if_requested(
        args=args,
        model_cache_file=str(model_cache_path),
        config=config,
        logger=logger,
    )

    test_result = None
    logger.info("Evaluation started.")
    try:
        test_result = executor.evaluate(test_data)
        sync_legacy_directory_to_runtime(exp_id, "evaluate_cache")  # 同步旧版评估缓存到运行时目录
        logger.info("Evaluation finished.")
    except Exception as exc:
        logger.warning("Evaluation failed after weights were saved: %s", exc, exc_info=True)
    return {
        "exp_id": exp_id,
        "model": args.model,
        "dataset": args.dataset,
        "dry_run": False,
        "test_result": test_result,
        "model_cache_file": str(model_cache_path.resolve()),
        "exported_weights_path": exported_weights_path,
        "exported_config_path": exported_config_path,
    }


def main() -> None:
    """脚本主入口：解析命令行参数并执行训练流程。"""
    args = build_parser().parse_args()
    result = run_training(args)
    print(result)


if __name__ == "__main__":
    main()
