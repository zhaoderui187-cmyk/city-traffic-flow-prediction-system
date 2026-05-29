"""
持久化层 Repository 抽象模块。

定义数据持久化的抽象接口，支持多种后端实现（如 SQLite、PostgreSQL、Redis 等）。
当前提供 SQLite 实现作为默认后端。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class PersistenceRepository(ABC):
    """数据持久化仓库抽象基类。"""

    @abstractmethod
    def record_prediction(self, request_payload: Dict[str, Any], response_payload: Dict[str, Any]) -> str:
        """
        持久化一条预测记录。

        Args:
            request_payload: 预测请求参数字典
            response_payload: 预测响应结果字典
        Returns:
            新记录的 record_id
        """
        ...

    @abstractmethod
    def record_decision(self, request_payload: Dict[str, Any], response_payload: Dict[str, Any]) -> str:
        """
        持久化一条 LLM 决策记录。

        Args:
            request_payload: 决策请求参数字典
            response_payload: 决策响应结果字典
        Returns:
            新记录的 record_id
        """
        ...

    @abstractmethod
    def record_service_log(self, event_type: str, level: str, detail: str) -> Optional[int]:
        """
        持久化一条服务日志。

        Args:
            event_type: 事件类型（如 "predict_request"、"prediction_persistence"）
            level: 日志级别（如 "ERROR"、"WARNING"）
            detail: 事件详情
        Returns:
            新记录的自增 ID
        """
        ...

    @abstractmethod
    def query_history_records(self, limit: int = 12) -> Dict[str, List[Dict[str, Any]]]:
        """
        查询历史记录（预测记录、决策记录、服务日志）。

        Args:
            limit: 每类记录返回的最大条数
        Returns:
            包含 prediction_records、decision_records、service_logs 三个列表的字典
        """
        ...


class SQLiteRepository(PersistenceRepository):
    """SQLite 持久化仓库实现。"""

    def __init__(self) -> None:
        """初始化 SQLite 仓库。"""
        from my_traffic_system.persistence import (
            record_prediction as _record_prediction,
            record_decision as _record_decision,
            record_service_log as _record_service_log,
            query_history_records as _query_history_records,
        )
        self._record_prediction = _record_prediction
        self._record_decision = _record_decision
        self._record_service_log = _record_service_log
        self._query_history_records = _query_history_records

    def record_prediction(self, request_payload: Dict[str, Any], response_payload: Dict[str, Any]) -> str:
        """持久化一条预测记录。"""
        return self._record_prediction(request_payload, response_payload)

    def record_decision(self, request_payload: Dict[str, Any], response_payload: Dict[str, Any]) -> str:
        """持久化一条 LLM 决策记录。"""
        return self._record_decision(request_payload, response_payload)

    def record_service_log(self, event_type: str, level: str, detail: str) -> Optional[int]:
        """持久化一条服务日志。"""
        return self._record_service_log(event_type, level, detail)

    def query_history_records(self, limit: int = 12) -> Dict[str, List[Dict[str, Any]]]:
        """查询历史记录。"""
        return self._query_history_records(limit)


# 全局仓库实例（默认使用 SQLite）
_repository: Optional[PersistenceRepository] = None


def get_repository() -> PersistenceRepository:
    """
    获取全局持久化仓库实例。

    Returns:
        PersistenceRepository 实例
    """
    global _repository
    if _repository is None:
        _repository = SQLiteRepository()
    return _repository


def set_repository(repository: PersistenceRepository) -> None:
    """
    设置全局持久化仓库实例。

    Args:
        repository: PersistenceRepository 实例
    """
    global _repository
    _repository = repository


def reset_repository() -> None:
    """重置全局持久化仓库实例（恢复默认 SQLite 实现）。"""
    global _repository
    _repository = None


# 模块公开 API
__all__ = [
    "PersistenceRepository",
    "SQLiteRepository",
    "get_repository",
    "set_repository",
    "reset_repository",
]
