from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict

from .framework_adapter import REPO_ROOT


def camel_to_snake(name: str) -> str:
    first_pass = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first_pass).lower()


def load_class_from_file(module_name: str, file_path: Path, class_name: str):
    if not file_path.exists():
        raise FileNotFoundError(f"Unable to find module file for {class_name}: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create import spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise AttributeError(f"Class {class_name} was not found in {file_path}") from exc


def load_model_instance(config, data_feature: Dict[str, Any]):
    model_name = config["model"]
    task = config["task"]

    if task != "traffic_state_pred":
        raise NotImplementedError(
            f"Custom launcher currently supports task=traffic_state_pred only, but received {task}."
        )

    candidate_dirs = [
        REPO_ROOT / "libcity" / "model" / "traffic_flow_prediction",
        REPO_ROOT / "libcity" / "model" / "traffic_speed_prediction",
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
    package_name = "libcity.executor"
    abstract_module_name = "libcity.executor.abstract_executor"

    if package_name in sys.modules and abstract_module_name in sys.modules:
        return

    package_dir = REPO_ROOT / "libcity" / "executor"
    abstract_file = package_dir / "abstract_executor.py"

    package_module = types.ModuleType(package_name)
    package_module.__path__ = [str(package_dir.resolve())]
    package_module.__package__ = package_name

    abstract_spec = importlib.util.spec_from_file_location(abstract_module_name, abstract_file)
    if abstract_spec is None or abstract_spec.loader is None:
        raise ImportError(f"Unable to create import spec for executor shim: {abstract_file}")

    abstract_module = importlib.util.module_from_spec(abstract_spec)
    sys.modules[package_name] = package_module
    sys.modules[abstract_module_name] = abstract_module
    abstract_spec.loader.exec_module(abstract_module)

    package_module.abstract_executor = abstract_module
    if hasattr(abstract_module, "AbstractExecutor"):
        package_module.AbstractExecutor = abstract_module.AbstractExecutor


def load_executor_instance(config, model, data_feature: Dict[str, Any]):
    executor_name = config["executor"]
    candidate_names = [
        f"{camel_to_snake(executor_name)}.py",
        f"{executor_name.replace('Executor', '').lower()}_executor.py",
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

    install_executor_package_shim()
    class_obj = load_class_from_file(
        module_name=f"my_traffic_system.dynamic_executor_{executor_name}",
        file_path=candidate_file,
        class_name=executor_name,
    )
    return class_obj(config, model, data_feature)
