from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from my_traffic_system.engine import REPO_ROOT


DB_ROOT = REPO_ROOT / "my_traffic_system" / "runtime_cache"
DB_PATH = DB_ROOT / "traffic_system.db"
SQLITE_TIMEOUT_SECONDS = 30.0
DEFAULT_HISTORY_LIMIT = 12
MAX_HISTORY_LIMIT = 50
_DATABASE_LOCK = threading.Lock()
_DATABASE_READY = False


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS prediction_record (
    record_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    model_name TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    sample_offset INTEGER NOT NULL DEFAULT 0,
    horizon_steps INTEGER,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    request_payload TEXT NOT NULL,
    response_summary TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_prediction_model_time
    ON prediction_record (model_name, dataset_name, created_at DESC);

CREATE TABLE IF NOT EXISTS decision_record (
    record_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    llm_provider TEXT NOT NULL,
    llm_model TEXT NOT NULL,
    is_fallback INTEGER NOT NULL DEFAULT 0,
    request_payload TEXT NOT NULL,
    strategy_text TEXT NOT NULL,
    optimized_adjustments TEXT NOT NULL,
    response_summary TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_decision_provider_time
    ON decision_record (llm_provider, created_at DESC);

CREATE TABLE IF NOT EXISTS service_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    event_type TEXT NOT NULL,
    level TEXT NOT NULL,
    detail TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_service_log_event_time
    ON service_log (event_type, created_at DESC);
"""


def _configure_connection(connection: sqlite3.Connection) -> sqlite3.Connection:
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA busy_timeout = {int(SQLITE_TIMEOUT_SECONDS * 1000)}")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _connect_database() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=SQLITE_TIMEOUT_SECONDS)
    return _configure_connection(connection)


def _ensure_database() -> None:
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
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _json_loads(payload: str) -> Dict[str, Any]:
    try:
        loaded = json.loads(payload)
    except (TypeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def normalize_history_limit(limit: Any, default: int = DEFAULT_HISTORY_LIMIT) -> int:
    try:
        parsed = int(limit)
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(parsed, MAX_HISTORY_LIMIT))


def _get_connection() -> sqlite3.Connection:
    _ensure_database()
    return _connect_database()


def record_prediction(request_payload: Dict[str, Any], response_payload: Dict[str, Any]) -> str:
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
    return {
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "event_type": row["event_type"],
        "level": row["level"],
        "detail": row["detail"],
    }


def query_history_records(limit: Any = DEFAULT_HISTORY_LIMIT) -> Dict[str, List[Dict[str, Any]]]:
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
