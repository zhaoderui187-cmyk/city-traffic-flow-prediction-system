"""
模型注册中心：管理支持的模型列表和元数据。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelRegistration:
    """模型注册信息。"""
    name: str
    persistent: bool = True
    default_dataset: str = "PEMSD4"
    description: str = ""
    supported_datasets: List[str] = field(default_factory=lambda: ["PEMSD4"])


# 模型注册表
_REGISTRY: Dict[str, ModelRegistration] = {}


def register_model(registration: ModelRegistration) -> None:
    """注册一个模型。"""
    _REGISTRY[registration.name] = registration


def get_model_config(name: str) -> Optional[ModelRegistration]:
    """获取模型配置，不存在返回 None。"""
    return _REGISTRY.get(name)


def list_models() -> List[ModelRegistration]:
    """列出所有已注册模型。"""
    return list(_REGISTRY.values())


def get_supported_model_names() -> set:
    """获取所有支持的模型名称集合。"""
    return set(_REGISTRY.keys())


def get_persistent_model_names() -> set:
    """获取所有使用持久化引擎的模型名称集合。"""
    return {name for name, reg in _REGISTRY.items() if reg.persistent}


# 注册默认模型
for _model_name, _desc in [
    ("AGCRN", "自适应图卷积循环网络"),
    ("DCRNN", "扩散卷积循环神经网络"),
    ("STGCN", "时空图卷积网络"),
    ("GWNet", "图波网络"),
]:
    register_model(ModelRegistration(
        name=_model_name,
        persistent=True,
        default_dataset="PEMSD4",
        description=_desc,
    ))
