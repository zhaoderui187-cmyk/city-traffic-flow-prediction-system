"""
训练后端 -- 动态加载模型和执行器的实现模块。

本模块通过运行时动态导入（importlib）的方式加载 LibCity 中的模型类和执行器类，
避免了静态导入可能导致的依赖冲突。主要功能包括：
- 驼峰命名与下划线命名之间的转换
- 从指定文件路径动态加载 Python 类
- 根据配置信息查找并实例化模型对象
- 安装执行器包的 shim（垫片），确保抽象基类可被正确导入
- 根据配置信息查找并实例化执行器对象
"""

from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict

from .framework_adapter import REPO_ROOT


def camel_to_snake(name: str) -> str:
    """将驼峰命名（CamelCase）转换为下划线命名（snake_case）。

    例如: "TrafficStateExecutor" -> "traffic_state_executor"

    Args:
        name: 驼峰命名的字符串。

    Returns:
        str: 下划线命名的字符串（全小写）。
    """
    first_pass = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first_pass).lower()


def load_class_from_file(module_name: str, file_path: Path, class_name: str):
    """从指定文件路径动态加载 Python 类。

    使用 importlib 实现运行时模块加载，避免静态导入可能引发的依赖冲突。

    Args:
        module_name: 注册到 sys.modules 时使用的模块名称。
        file_path: Python 源文件的绝对路径。
        class_name: 要从模块中获取的类名。

    Returns:
        type: 加载到的类对象。

    Raises:
        FileNotFoundError: 当指定文件不存在时抛出。
        ImportError: 当无法创建导入规格时抛出。
        AttributeError: 当文件中找不到目标类时抛出。
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Unable to find module file for {class_name}: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create import spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # 注册模块，使后续引用可复用
    spec.loader.exec_module(module)     # 执行模块代码

    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise AttributeError(f"Class {class_name} was not found in {file_path}") from exc


def load_model_instance(config, data_feature: Dict[str, Any]):
    """根据配置信息动态加载并实例化模型。

    从 LibCity 的 traffic_flow_prediction 目录中查找模型文件，
    加载对应类并使用配置和数据特征进行实例化。

    Args:
        config: 训练配置对象，需包含 "model" 和 "task" 键。
        data_feature: 数据集特征字典，包含节点数、特征维度等信息。

    Returns:
        模型实例对象。

    Raises:
        NotImplementedError: 当任务类型不是 traffic_state_pred 时抛出。
        FileNotFoundError: 当找不到模型文件时抛出。
    """
    model_name = config["model"]
    task = config["task"]

    if task != "traffic_state_pred":
        raise NotImplementedError(
            f"Custom launcher currently supports task=traffic_state_pred only, but received {task}."
        )

    # 在候选目录中依次查找模型文件
    candidate_dirs = [
        REPO_ROOT / "libcity" / "model" / "traffic_flow_prediction",
    ]

    for candidate_dir in candidate_dirs:
        candidate_file = candidate_dir / f"{model_name}.py"
        if candidate_file.exists():
            class_obj = load_class_from_file(
                module_name=f"my_traffic_system.dynamic_model_{candidate_dir.name}_{model_name}",
                file_path=candidate_file,
                class_name=model_name,
            )
            return class_obj(config, data_feature)

    search_roots = ", ".join(str(path) for path in candidate_dirs)
    raise FileNotFoundError(f"Unable to locate model file for {model_name} under: {search_roots}")


def install_executor_package_shim() -> None:
    """安装 libcity.executor 包的垫片（shim）。

    当 libcity.executor 包及其 abstract_executor 子模块尚未被正常导入时，
    通过动态创建模块对象的方式注入到 sys.modules 中，使得执行器类的
    父类 (AbstractExecutor) 能够被正确解析。

    此函数是幂等的，重复调用不会产生副作用。
    """
    package_name = "libcity.executor"
    abstract_module_name = "libcity.executor.abstract_executor"

    if package_name in sys.modules and abstract_module_name in sys.modules:
        return  # 已安装，跳过

    package_dir = REPO_ROOT / "libcity" / "executor"
    abstract_file = package_dir / "abstract_executor.py"

    # 创建包模块对象并设置路径属性
    package_module = types.ModuleType(package_name)
    package_module.__path__ = [str(package_dir.resolve())]
    package_module.__package__ = package_name

    abstract_spec = importlib.util.spec_from_file_location(abstract_module_name, abstract_file)
    if abstract_spec is None or abstract_spec.loader is None:
        raise ImportError(f"Unable to create import spec for executor shim: {abstract_file}")

    abstract_module = importlib.util.module_from_spec(abstract_spec)
    # 将包模块和抽象执行器模块注册到 sys.modules
    sys.modules[package_name] = package_module
    sys.modules[abstract_module_name] = abstract_module
    abstract_spec.loader.exec_module(abstract_module)

    # 将抽象执行器模块挂载到包模块上，便于通过 package.module 形式访问
    package_module.abstract_executor = abstract_module
    if hasattr(abstract_module, "AbstractExecutor"):
        package_module.AbstractExecutor = abstract_module.AbstractExecutor


def load_executor_instance(config, model, data_feature: Dict[str, Any]):
    """根据配置信息动态加载并实例化执行器。

    执行器（Executor）负责模型的训练循环、评估流程和模型保存/加载。
    本函数会在 libcity/executor 目录中按命名规则查找执行器文件，
    安装必要的包垫片后加载并实例化对应的执行器类。

    Args:
        config: 训练配置对象，需包含 "executor" 键。
        model: 已实例化的模型对象。
        data_feature: 数据集特征字典。

    Returns:
        执行器实例对象。

    Raises:
        FileNotFoundError: 当找不到执行器文件时抛出。
    """
    executor_name = config["executor"]

    # 尝试多种命名风格来查找执行器文件
    candidate_names = [
        f"{camel_to_snake(executor_name)}.py",                          # 如 traffic_state_executor.py
        f"{executor_name.replace('Executor', '').lower()}_executor.py", # 如 trafficstate_executor.py
    ]
    candidate_file = None
    for filename in candidate_names:
        file_path = REPO_ROOT / "libcity" / "executor" / filename
        if file_path.exists():
            candidate_file = file_path
            break

    if candidate_file is None:
        raise FileNotFoundError(
            f"Unable to locate executor file for {executor_name} under {REPO_ROOT / 'libcity' / 'executor'}."
        )

    install_executor_package_shim()  # 确保执行器包的垫片已安装
    class_obj = load_class_from_file(
        module_name=f"my_traffic_system.dynamic_executor_{executor_name}",
        file_path=candidate_file,
        class_name=executor_name,
    )
    return class_obj(config, model, data_feature)
