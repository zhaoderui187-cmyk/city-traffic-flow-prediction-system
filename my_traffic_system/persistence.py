"""
数据持久化模块。

本模块基于 SQLite 数据库实现交通预测系统的数据持久化功能，存储三类记录：
1. 预测记录（prediction_record）：记录每次预测请求的参数和响应摘要。
2. 决策记录（decision_record）：记录 LLM 决策请求的参数和策略结果。
3. 服务日志（service_log）：记录系统运行中的事件和错误。

特性：
- 使用 WAL 模式和线程锁保证并发安全
- 数据库文件位于 runtime_cache/traffic_system.db
- 支持历史记录查询（带分页限制）
- JSON 序列化支持 ensure_ascii=False 以保留中文字符
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from my_traffic_system.engine import REPO_ROOT


# 数据库文件存储目录和路径
DB_ROOT = REPO_ROOT / "my_traffic_system" / "runtime_cache"
DB_PATH = DB_ROOT / "traffic_system.db"
# SQLite 忙等待超时时间（秒）
SQLITE_TIMEOUT_SECONDS = 30.0
# 历史记录默认和最大查询条数
DEFAULT_HISTORY_LIMIT = 12
MAX_HISTORY_LIMIT = 50
# 数据库初始化的线程锁（确保只初始化一次）
_DATABASE_LOCK = threading.Lock()
_DATABASE_READY = False


# 数据库建表 SQL（包含三张表和对应索引）
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS prediction_record (
    record_id TEXT PRIMARY KEY,           -- 记录唯一标识（UUID hex）
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),  -- 创建时间
    model_name TEXT NOT NULL,             -- 模型名称
    dataset_name TEXT NOT NULL,           -- 数据集名称
    sample_offset INTEGER NOT NULL DEFAULT 0,  -- 测试集样本偏移
    horizon_steps INTEGER,                -- 预测步数
    cache_hit INTEGER NOT NULL DEFAULT 0, -- 是否命中缓存（0/1）
    request_payload TEXT NOT NULL,        -- 请求参数（JSON）
    response_summary TEXT NOT NULL        -- 响应摘要（JSON）
);

CREATE INDEX IF NOT EXISTS idx_prediction_model_time
    ON prediction_record (model_name, dataset_name, created_at DESC);

CREATE TABLE IF NOT EXISTS decision_record (
    record_id TEXT PRIMARY KEY,           -- 记录唯一标识（UUID hex）
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),  -- 创建时间
    llm_provider TEXT NOT NULL,           -- LLM 提供商名称
    llm_model TEXT NOT NULL,              -- LLM 模型名称
    is_fallback INTEGER NOT NULL DEFAULT 0,  -- 是否为容灾降级（0/1）
    request_payload TEXT NOT NULL,        -- 请求参数（JSON）
    strategy_text TEXT NOT NULL,          -- 策略文本（可读格式）
    optimized_adjustments TEXT NOT NULL,  -- 优化调整系数（JSON）
    response_summary TEXT NOT NULL        -- 响应摘要（JSON）
);

CREATE INDEX IF NOT EXISTS idx_decision_provider_time
    ON decision_record (llm_provider, created_at DESC);

CREATE TABLE IF NOT EXISTS service_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, -- 自增主键
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),  -- 创建时间
    event_type TEXT NOT NULL,             -- 事件类型（如 predict_request、prediction_persistence）
    level TEXT NOT NULL,                  -- 日志级别（如 ERROR、WARNING）
    detail TEXT NOT NULL                  -- 事件详情
);

CREATE INDEX IF NOT EXISTS idx_service_log_event_time
    ON service_log (event_type, created_at DESC);
"""


def _configure_connection(connection: sqlite3.Connection) -> sqlite3.Connection:
    """配置 SQLite 连接的性能和并发参数。"""
    connection.row_factory = sqlite3.Row  # 使查询结果可通过列名访问
    connection.execute(f"PRAGMA busy_timeout = {int(SQLITE_TIMEOUT_SECONDS * 1000)}")  # 忙等待超时
    connection.execute("PRAGMA journal_mode = WAL")  # 启用 WAL 模式提高并发性能
    connection.execute("PRAGMA synchronous = NORMAL")  # 平衡安全性和写入性能
    connection.execute("PRAGMA foreign_keys = ON")  # 启用外键约束
    return connection


def _connect_database() -> sqlite3.Connection:
    """创建并配置一个新的数据库连接。"""
    connection = sqlite3.connect(DB_PATH, timeout=SQLITE_TIMEOUT_SECONDS)
    return _configure_connection(connection)


def _ensure_database() -> None:
    """确保数据库已初始化（创建目录、建表），使用双重检查锁定模式。"""
    global _DATABASE_READY
    if _DATABASE_READY:
        return

    with _DATABASE_LOCK:
        if _DATABASE_READY:
            return
        DB_ROOT.mkdir(parents=True, exist_ok=True)
        with _connect_database() as connection:
            connection.executescript(SCHEMA_SQL)
            connection.commit()
        _DATABASE_READY = True


def _json_dumps(payload: Dict[str, Any]) -> str:
    """将字典序列化为 JSON 字符串（保留中文、按键名排序）。"""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _json_loads(payload: str) -> Dict[str, Any]:
    """安全地反序列化 JSON 字符串为字典，解析失败时返回空字典。"""
    try:
        loaded = json.loads(payload)
    except (TypeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def normalize_history_limit(limit: Any, default: int = DEFAULT_HISTORY_LIMIT) -> int:
    """规范化历史记录查询的条数限制，确保在 [1, MAX_HISTORY_LIMIT] 范围内。"""
    try:
        parsed = int(limit)
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(parsed, MAX_HISTORY_LIMIT))


def _get_connection() -> sqlite3.Connection:
    """获取数据库连接（确保数据库已初始化）。"""
    _ensure_database()
    return _connect_database()


def record_prediction(request_payload: Dict[str, Any], response_payload: Dict[str, Any]) -> str:
    """
    持久化一条预测记录。

    从响应中提取摘要信息（成功状态、缓存命中、时间戳、KPI 等），
    与请求参数一起存入 prediction_record 表。

    Args:
        request_payload: 预测请求参数字典
        response_payload: 预测响应结果字典
    Returns:
        新记录的 record_id
    """
    response_summary = {
        "success": bool(response_payload.get("success", False)),
        "service_mode": response_payload.get("service_mode"),
        "cache_hit": bool(response_payload.get("cache_hit", False)),
        "model_name": response_payload.get("model_name"),
        "dataset_name": response_payload.get("dataset_name"),
        "prediction_timestamps": response_payload.get("prediction_timestamps", []),
        "kpi_snapshot": response_payload.get("kpi_snapshot"),
        "model_metrics": response_payload.get("model_metrics"),
    }
    record_id = uuid4().hex
    with _get_connection() as connection:
        connection.execute(
            """
            INSERT INTO prediction_record (
                record_id, model_name, dataset_name, sample_offset, horizon_steps,
                cache_hit, request_payload, response_summary
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                str(response_payload.get("model_name") or request_payload.get("model_name") or "UNKNOWN"),
                str(response_payload.get("dataset_name") or request_payload.get("dataset_name") or "UNKNOWN"),
                int(request_payload.get("sample_offset", 0)),
                int(request_payload["horizon_steps"]) if request_payload.get("horizon_steps") is not None else None,
                1 if response_summary["cache_hit"] else 0,
                _json_dumps(request_payload),
                _json_dumps(response_summary),
            ),
        )
        connection.commit()
    return record_id


def record_decision(request_payload: Dict[str, Any], response_payload: Dict[str, Any]) -> str:
    """
    持久化一条 LLM 决策记录。

    从响应中提取摘要信息（提供商、模型、是否容灾、策略文本等），
    与请求参数一起存入 decision_record 表。

    Args:
        request_payload: 决策请求参数字典
        response_payload: 决策响应结果字典
    Returns:
        新记录的 record_id
    """
    response_summary = {
        "success": bool(response_payload.get("success", False)),
        "llm_provider": response_payload.get("llm_provider"),
        "llm_model": response_payload.get("llm_model"),
        "is_fallback": bool(response_payload.get("is_fallback", False)),
        "fallback_reason": response_payload.get("fallback_reason"),
        "structured_strategy": response_payload.get("structured_strategy"),
    }
    record_id = uuid4().hex
    with _get_connection() as connection:
        connection.execute(
            """
            INSERT INTO decision_record (
                record_id, llm_provider, llm_model, is_fallback, request_payload,
                strategy_text, optimized_adjustments, response_summary
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                str(response_payload.get("llm_provider") or "unknown"),
                str(response_payload.get("llm_model") or "unknown"),
                1 if response_summary["is_fallback"] else 0,
                _json_dumps(request_payload),
                str(response_payload.get("strategy_text") or ""),
                _json_dumps({"optimized_adjustments": response_payload.get("optimized_adjustments", [])}),
                _json_dumps(response_summary),
            ),
        )
        connection.commit()
    return record_id


def record_service_log(event_type: str, level: str, detail: str) -> Optional[int]:
    """
    持久化一条服务日志。

    Args:
        event_type: 事件类型（如 "predict_request"、"prediction_persistence"）
        level: 日志级别（如 "ERROR"、"WARNING"）
        detail: 事件详情
    Returns:
        新记录的自增 ID
    """
    with _get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO service_log (event_type, level, detail)
            VALUES (?, ?, ?)
            """,
            (event_type, level, detail),
        )
        connection.commit()
        return int(cursor.lastrowid)


def _prediction_history_item(row: sqlite3.Row) -> Dict[str, Any]:
    """将预测记录的数据库行转换为 API 响应格式的字典。"""
    response_summary = _json_loads(row["response_summary"])
    kpi_snapshot = response_summary.get("kpi_snapshot")
    model_metrics = response_summary.get("model_metrics")
    prediction_timestamps = response_summary.get("prediction_timestamps")

    return {
        "record_id": row["record_id"],
        "created_at": row["created_at"],
        "model_name": row["model_name"],
        "dataset_name": row["dataset_name"],
        "sample_offset": row["sample_offset"],
        "horizon_steps": row["horizon_steps"],
        "cache_hit": bool(row["cache_hit"]),
        "success": bool(response_summary.get("success", False)),
        "service_mode": response_summary.get("service_mode"),
        "prediction_timestamps": prediction_timestamps if isinstance(prediction_timestamps, list) else [],
        "kpi_snapshot": kpi_snapshot if isinstance(kpi_snapshot, dict) else None,
        "model_metrics": model_metrics if isinstance(model_metrics, dict) else None,
    }


def _decision_history_item(row: sqlite3.Row) -> Dict[str, Any]:
    """将决策记录的数据库行转换为 API 响应格式的字典。"""
    response_summary = _json_loads(row["response_summary"])
    adjustments_payload = _json_loads(row["optimized_adjustments"])
    optimized_adjustments = adjustments_payload.get("optimized_adjustments", [])
    structured_strategy = response_summary.get("structured_strategy")

    return {
        "record_id": row["record_id"],
        "created_at": row["created_at"],
        "llm_provider": row["llm_provider"],
        "llm_model": row["llm_model"],
        "is_fallback": bool(row["is_fallback"]),
        "fallback_reason": response_summary.get("fallback_reason"),
        "success": bool(response_summary.get("success", False)),
        "strategy_text": row["strategy_text"],
        "optimized_adjustments": optimized_adjustments if isinstance(optimized_adjustments, list) else [],
        "structured_strategy": structured_strategy if isinstance(structured_strategy, dict) else None,
    }


def _service_log_item(row: sqlite3.Row) -> Dict[str, Any]:
    """将服务日志的数据库行转换为 API 响应格式的字典。"""
    return {
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "event_type": row["event_type"],
        "level": row["level"],
        "detail": row["detail"],
    }


def query_history_records(limit: Any = DEFAULT_HISTORY_LIMIT) -> Dict[str, List[Dict[str, Any]]]:
    """
    查询历史记录（预测记录、决策记录、服务日志）。

    每类记录按创建时间倒序返回指定条数。

    Args:
        limit: 每类记录返回的最大条数
    Returns:
        包含 prediction_records、decision_records、service_logs 三个列表的字典
    """
    normalized_limit = normalize_history_limit(limit)

    with _get_connection() as connection:
        prediction_rows = connection.execute(
            """
            SELECT record_id, created_at, model_name, dataset_name, sample_offset,
                   horizon_steps, cache_hit, response_summary
            FROM prediction_record
            ORDER BY created_at DESC, record_id DESC
            LIMIT ?
            """,
            (normalized_limit,),
        ).fetchall()
        decision_rows = connection.execute(
            """
            SELECT record_id, created_at, llm_provider, llm_model, is_fallback,
                   strategy_text, optimized_adjustments, response_summary
            FROM decision_record
            ORDER BY created_at DESC, record_id DESC
            LIMIT ?
            """,
            (normalized_limit,),
        ).fetchall()
        service_log_rows = connection.execute(
            """
            SELECT id, created_at, event_type, level, detail
            FROM service_log
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (normalized_limit,),
        ).fetchall()

    return {
        "prediction_records": [_prediction_history_item(row) for row in prediction_rows],
        "decision_records": [_decision_history_item(row) for row in decision_rows],
        "service_logs": [_service_log_item(row) for row in service_log_rows],
    }


# 模块公开 API
__all__ = [
    "DB_PATH",
    "DEFAULT_HISTORY_LIMIT",
    "MAX_HISTORY_LIMIT",
    "SCHEMA_SQL",
    "normalize_history_limit",
    "query_history_records",
    "record_decision",
    "record_prediction",
    "record_service_log",
]
