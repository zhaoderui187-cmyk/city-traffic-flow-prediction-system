"""
交通预测与决策分析 API 服务器。

提供三大接口：
1. /api/predict   — 交通流量预测（持久化引擎 + 运行时数据集两种模式）
2. /api/llm_decision — LLM 交通指挥决策（DeepSeek / 通义千问，自动容灾降级）
3. /api/history    — 历史记录查询
4. /api/datasets/import — 自定义数据集导入

配置优先级：环境变量 > local_settings.json > 代码默认值。
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import logging
import os
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request
from uuid import uuid4

import numpy as np
import structlog
import torch
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from my_traffic_system.data_generator import TrafficGenerator
from my_traffic_system.engine import (
    ConfigParser,
    LEGACY_CACHE_ROOT,
    REPO_ROOT,
    RUNTIME_CACHE_ROOT,
    get_dataset,
    get_model,
    safe_float,
)
from my_traffic_system.persistence import (
    query_history_records,
    record_decision,
    record_prediction,
    record_service_log,
)
from my_traffic_system.persistent_inference import PersistentEngineManager


# 结构化日志配置（structlog）
def _setup_structlog() -> None:
    """配置 structlog 结构化日志。"""
    # 配置 structlog 处理器链
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.dev.ConsoleRenderer() if sys.stderr.isatty() else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

def _setup_log_rotation() -> None:
    """配置日志轮转（RotatingFileHandler）。"""
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "api_server.log"
    
    # 配置根日志记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    # 移除现有的处理器
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(console_format)
    root_logger.addHandler(console_handler)
    
    # 文件处理器（轮转）
    from logging.handlers import RotatingFileHandler
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_format)
    root_logger.addHandler(file_handler)

# 初始化结构化日志
_setup_structlog()
_setup_log_rotation()

# 模块级日志记录器（兼容标准 logging 和 structlog）
LOGGER = logging.getLogger("my_traffic_system.api_server")

# structlog 日志记录器（用于结构化日志）
STRUCTLOG_LOGGER = structlog.get_logger("my_traffic_system.api_server")

SUPPORTED_MODELS = {"AGCRN", "DCRNN", "STGCN", "GWNet"}  # 当前支持的模型
PERSISTENT_MODELS = {"AGCRN", "DCRNN", "STGCN", "GWNet"}  # 使用持久化引擎的模型
DEFAULT_PERSISTENT_DATASET = "PEMSD4"          # 默认持久化数据集

# DeepSeek 大模型默认配置
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"
DEFAULT_DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"

# 通义千问大模型默认配置
DEFAULT_QWEN_MODEL = "qwen-plus"
DEFAULT_QWEN_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

LOCAL_SETTINGS_PATH = REPO_ROOT / "my_traffic_system" / "local_settings.json"
RESERVED_CONFIG_KEYS = {"task", "model", "dataset", "saved_model", "train", "exp_id"}

# 交通指挥响应等级
VALID_COMMAND_LEVELS = {"green", "yellow", "orange", "red"}
COMMAND_LEVEL_LABELS = {"green": "绿色", "yellow": "黄色", "orange": "橙色", "red": "红色"}
COMMAND_LEVEL_ALIASES = {
    "绿色": "green", "绿": "green", "正常": "green",
    "黄色": "yellow", "黄": "yellow", "关注": "yellow",
    "橙色": "orange", "橙": "orange", "严重": "orange",
    "红色": "red", "红": "red", "最高": "red",
}
PEAK_PERIOD_LABELS = {
    "morning_peak": "早高峰", "evening_peak": "晚高峰",
    "night_window": "夜间时段", "flat_period": "平峰时段",
}

ENGINE_MANAGER = PersistentEngineManager()     # 持久化引擎单例

# 评估指标 LRU 缓存（容量限制 64 条，防止长时间运行内存泄漏）
_MODEL_METRICS_CACHE_LIMIT = 64
MODEL_METRICS_CACHE: "OrderedDict[str, Optional[Dict[str, Any]]]" = OrderedDict()

# 本地设置缓存（按文件修改时间戳刷新）
LOCAL_SETTINGS_CACHE: Optional[Dict[str, Any]] = None
LOCAL_SETTINGS_MTIME: Optional[float] = None

# 持久化线程池（异步写入SQLite，避免阻塞请求线程）
_PERSIST_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="persist")


def _persist_prediction_sync(request: PredictRequest, response: Dict[str, Any]) -> None:
    """同步持久化预测记录（在线程池中执行）。"""
    try:
        record_id = record_prediction(request.model_dump(), response)
        response["prediction_record_id"] = record_id
    except Exception as exc:
        LOGGER.warning("Failed to persist prediction record: %s", exc)
        try:
            record_service_log("prediction_persistence", "WARNING", f"Failed to persist prediction: {exc}")
        except Exception:
            return


def _persist_prediction_async(request: PredictRequest, response: Dict[str, Any]) -> None:
    """异步持久化预测记录（提交到线程池，不阻塞主线程）。"""
    _PERSIST_POOL.submit(_persist_prediction_sync, request, response)


def _persist_decision_sync(request: LLMDecisionRequest, response: Dict[str, Any]) -> None:
    """同步持久化 LLM 决策记录（在线程池中执行）。"""
    try:
        record_id = record_decision(request.model_dump(), response)
        response["decision_record_id"] = record_id
    except Exception as exc:
        LOGGER.warning("Failed to persist decision record: %s", exc)
        try:
            record_service_log("decision_persistence", "WARNING", f"Failed to persist decision: {exc}")
        except Exception:
            return


def _persist_decision_async(request: LLMDecisionRequest, response: Dict[str, Any]) -> None:
    """异步持久化 LLM 决策记录（提交到线程池，不阻塞主线程）。"""
    _PERSIST_POOL.submit(_persist_decision_sync, request, response)


def _load_local_settings() -> Dict[str, Any]:
    """加载 local_settings.json 并按 mtime 缓存，避免每次请求都解析文件。"""
    global LOCAL_SETTINGS_CACHE, LOCAL_SETTINGS_MTIME

    if not LOCAL_SETTINGS_PATH.exists():
        LOCAL_SETTINGS_CACHE = {}
        LOCAL_SETTINGS_MTIME = None
        return LOCAL_SETTINGS_CACHE

    # 检查文件修改时间，若未变化则直接返回缓存
    current_mtime: Optional[float]
    try:
        current_mtime = LOCAL_SETTINGS_PATH.stat().st_mtime
    except OSError:
        current_mtime = None

    if LOCAL_SETTINGS_CACHE is not None and LOCAL_SETTINGS_MTIME == current_mtime:
        return LOCAL_SETTINGS_CACHE

    try:
        # Accept UTF-8 files saved with or without BOM from Windows editors.
        loaded = json.loads(LOCAL_SETTINGS_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        LOGGER.warning("Failed to read local settings from %s, falling back to env/defaults.", LOCAL_SETTINGS_PATH)
        LOCAL_SETTINGS_CACHE = {}
        LOCAL_SETTINGS_MTIME = current_mtime
        return LOCAL_SETTINGS_CACHE

    if not isinstance(loaded, dict):
        LOGGER.warning("Local settings file %s is not a JSON object, ignoring it.", LOCAL_SETTINGS_PATH)
        LOCAL_SETTINGS_CACHE = {}
        LOCAL_SETTINGS_MTIME = current_mtime
        return LOCAL_SETTINGS_CACHE

    LOCAL_SETTINGS_CACHE = loaded
    LOCAL_SETTINGS_MTIME = current_mtime
    return LOCAL_SETTINGS_CACHE


def _get_setting(name: str, default: str = "") -> str:
    """获取配置项：环境变量 > local_settings.json > 默认值。"""
    env_value = os.getenv(name)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    local_value = _load_local_settings().get(name)
    if isinstance(local_value, str) and local_value.strip():
        return local_value.strip()
    if local_value is not None and str(local_value).strip():
        return str(local_value).strip()
    return default


def _reset_local_settings_cache() -> None:
    """清除本地设置缓存。"""
    global LOCAL_SETTINGS_CACHE, LOCAL_SETTINGS_MTIME
    LOCAL_SETTINGS_CACHE = None
    LOCAL_SETTINGS_MTIME = None


def _get_int_setting(name: str, default: int, *, minimum: int = 1) -> int:
    """获取整数配置项，解析失败返回默认值，确保 >= minimum。"""
    raw_value = _get_setting(name, str(default)).strip()
    try:
        parsed = int(raw_value)
    except ValueError:
        LOGGER.warning("Invalid integer setting %s=%r. Falling back to %s.", name, raw_value, default)
        parsed = default
    return max(minimum, parsed)


def _parse_cors_origins() -> List[str]:
    """解析 CORS 来源列表（环境变量 MY_TRAFFIC_CORS_ORIGINS，逗号分隔）。"""
    # 安全加固：默认仅允许开发环境地址，生产环境必须显式配置
    default_origins = "http://localhost:5173,http://localhost:4173,http://127.0.0.1:5173,http://127.0.0.1:4173"
    raw = os.getenv("MY_TRAFFIC_CORS_ORIGINS", default_origins).strip()
    if not raw:
        return [origin.strip() for origin in default_origins.split(",")]
    if raw == "*":
        LOGGER.warning("CORS configured to allow all origins ('*'). This is insecure for production!")
        return ["*"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    # 验证 URL 格式
    valid_origins = []
    for origin in origins:
        if origin.startswith(("http://", "https://")):
            valid_origins.append(origin)
        else:
            LOGGER.warning("Invalid CORS origin ignored (must start with http:// or https://): %s", origin)
    return valid_origins if valid_origins else [origin.strip() for origin in default_origins.split(",")]


class PredictRequest(BaseModel):
    """交通流量预测请求。"""
    model_name: str = "AGCRN"
    weights_path: str
    config_json_path: Optional[str] = None
    generator_params: Dict[str, Any] = Field(default_factory=dict)
    traffic_context: Dict[str, Any] = Field(default_factory=dict)
    runtime_overrides: Dict[str, Any] = Field(default_factory=dict)
    dataset_name: str = DEFAULT_PERSISTENT_DATASET
    sample_offset: int = 0
    runtime_dataset_name: Optional[str] = None
    horizon_steps: Optional[int] = None
    single_step: bool = False
    keep_runtime_dataset: bool = False


class LLMDecisionRequest(BaseModel):
    """LLM 交通指挥决策请求。"""
    congestion_metrics: Dict[str, Any] = Field(default_factory=dict)
    predicted_series: Optional[Any] = None
    horizon_steps: Optional[int] = None
    include_prompt_preview: bool = False


# 速率限制配置
_rate_limit_disabled = os.getenv("MY_TRAFFIC_RATE_LIMIT_DISABLED", "false").lower() == "true"
if _rate_limit_disabled:
    LOGGER.info("Rate limiting is disabled via MY_TRAFFIC_RATE_LIMIT_DISABLED=true")
    limiter = Limiter(key_func=get_remote_address, enabled=False)
else:
    limiter = Limiter(key_func=get_remote_address)

# 创建 FastAPI 应用并配置 CORS
app = FastAPI(
    title="交通预测与决策分析 API",
    description="""
## 交通流量预测与 LLM 决策分析系统

本系统提供三大核心功能：

### 1. 交通流量预测 (`/api/predict`)
- 支持 AGCRN、DCRNN、STGCN、GWNet 等多种深度学习模型
- 持久化引擎：首次加载后跨请求复用，显著降低推理延迟
- 运行时数据集：支持动态生成合成数据集进行预测

### 2. LLM 交通指挥决策 (`/api/llm_decision`)
- 集成 DeepSeek 和通义千问等大语言模型
- 根据拥堵指标生成管控策略和优化调整系数
- 自动容灾降级：LLM 不可用时切换为本地模拟决策

### 3. 历史记录查询 (`/api/history`)
- 查询预测记录、决策记录和服务日志
- 支持分页和条数限制

### 4. 数据集导入 (`/api/datasets/import`)
- 上传 .geo/.rel/.dyna 文件自动生成配置

## 配置说明
配置优先级：环境变量 > local_settings.json > 代码默认值

## 安全特性
- CORS 跨域控制
- 速率限制保护
- 路径遍历防护
- 模型权重安全加载
    """,
    version="0.1.0",
    contact={
        "name": "My Traffic System",
        "url": "https://github.com/your-org/my-traffic-system",
        "email": "support@example.com",
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    openapi_tags=[
        {
            "name": "预测",
            "description": "交通流量预测相关接口",
        },
        {
            "name": "决策",
            "description": "LLM 交通指挥决策相关接口",
        },
        {
            "name": "历史",
            "description": "历史记录查询接口",
        },
        {
            "name": "数据管理",
            "description": "数据集导入等管理接口",
        },
        {
            "name": "系统",
            "description": "健康检查、就绪探针等系统接口",
        },
    ],
)
app.state.limiter = limiter

# 速率限制错误处理
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded: {exc.detail}"}
    )

_cors_origins = _parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """应用启动时预加载默认模型（后台线程执行，不阻塞 uvicorn 启动）。"""
    import threading

    def _preload_models():
        """在后台线程中预加载所有持久化模型。"""
        default_weights_dir = REPO_ROOT / "my_traffic_system" / "weights"
        for model_name in PERSISTENT_MODELS:
            try:
                # 查找默认权重文件
                weights_candidates = list(default_weights_dir.glob(f"{model_name}*.pt"))
                if not weights_candidates:
                    weights_candidates = list(default_weights_dir.glob(f"{model_name}*.pth"))
                if not weights_candidates:
                    STRUCTLOG_LOGGER.warning("no_weights_found", model=model_name, action="skip_preload")
                    continue

                weights_path = weights_candidates[0]
                start_time = time.time()
                ENGINE_MANAGER.get_engine(
                    model_name=model_name,
                    dataset_name=DEFAULT_PERSISTENT_DATASET,
                    weights_path=weights_path,
                    merged_overrides={},
                    load_weights_fn=_load_weights,
                )
                elapsed = time.time() - start_time
                STRUCTLOG_LOGGER.info(
                    "model_preloaded",
                    model=model_name,
                    weights_file=weights_path.name,
                    elapsed_seconds=round(elapsed, 2),
                )
            except Exception as exc:
                STRUCTLOG_LOGGER.warning(
                    "preload_failed",
                    model=model_name,
                    error=str(exc),
                    error_type=type(exc).__name__,
                )

    # 后台线程执行预加载，不阻塞启动
    preload_thread = threading.Thread(target=_preload_models, daemon=True, name="model-preloader")
    preload_thread.start()
    STRUCTLOG_LOGGER.info("model_preloading_started", thread_name="model-preloader", models=list(PERSISTENT_MODELS))


def _resolve_user_path(path_str: str) -> Path:
    """将路径字符串解析为绝对路径（相对路径基于仓库根目录），并检查路径遍历攻击。"""
    path = Path(path_str)
    if not path.is_absolute():
        path = REPO_ROOT / path
    resolved = path.resolve()

    # 安全加固：检查解析后的路径是否在允许的目录范围内
    allowed_roots = [REPO_ROOT, RUNTIME_CACHE_ROOT, LEGACY_CACHE_ROOT]
    if not any(
        resolved == root or str(resolved).startswith(str(root) + os.sep)
        for root in allowed_roots
    ):
        raise HTTPException(
            status_code=403,
            detail="Access denied: path outside allowed directories."
        )
    return resolved


def _flatten_config(config_data: Dict[str, Any]) -> Dict[str, Any]:
    """展平嵌套配置字典，去除保留键，合并 info 子字典。"""
    flattened: Dict[str, Any] = {}
    for key, value in config_data.items():
        if key in RESERVED_CONFIG_KEYS:
            continue
        if key == "info" and isinstance(value, dict):
            for info_key, info_value in value.items():
                if info_key not in RESERVED_CONFIG_KEYS:
                    flattened[info_key] = info_value
        else:
            flattened[key] = value
    return flattened


def _load_optional_config_json(config_json_path: Optional[str]) -> Dict[str, Any]:
    """加载可选的 JSON 配置文件，路径为 None 则返回空字典。"""
    if not config_json_path:
        return {}
    config_path = _resolve_user_path(config_json_path)
    if not config_path.exists():
        raise HTTPException(status_code=404, detail=f"Config JSON not found: {config_path}")
    try:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config JSON: {exc}") from exc
    if not isinstance(config_data, dict):
        raise HTTPException(status_code=400, detail="config_json_path must point to a JSON object.")
    return _flatten_config(config_data)


def _build_runtime_dataset_name(request: PredictRequest) -> str:
    """构建运行时数据集名称：优先用用户指定名，否则自动生成带随机后缀的名称。"""
    if request.runtime_dataset_name:
        return request.runtime_dataset_name.strip()
    token = uuid4().hex[:8].upper()
    return f"API_RUNTIME_{request.model_name.upper()}_{token}"


def _normalize_model_name(model_name: str) -> str:
    """模型名转大写并验证是否支持，不支持则抛 400。"""
    name = model_name.strip().upper()
    if name not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model_name '{model_name}'. Supported models: {sorted(SUPPORTED_MODELS)}",
        )
    return name


def _safe_metric_float(value: Any) -> Optional[float]:
    """安全转浮点数，NaN/Inf 或类型错误返回 None。"""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def _find_evaluation_csv(model_name: str, dataset_name: str, weights_path: Path) -> Optional[Path]:
    """查找模型评估 CSV：先从权重旁的 JSON 快照定位 exp_id，再按文件名模式匹配。"""
    candidate_paths: List[Path] = []

    config_snapshot_path = weights_path.with_suffix(".json")
    if config_snapshot_path.exists():
        try:
            config_snapshot = json.loads(config_snapshot_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            config_snapshot = {}
        exp_id = config_snapshot.get("exp_id")
        if exp_id is not None:
            for cache_root in (RUNTIME_CACHE_ROOT, LEGACY_CACHE_ROOT):
                evaluate_dir = cache_root / str(exp_id) / "evaluate_cache"
                if evaluate_dir.exists():
                    candidate_paths.extend(
                        sorted(evaluate_dir.glob("*.csv"), key=lambda item: item.stat().st_mtime, reverse=True)
                    )

    pattern = f"*_{model_name}_{dataset_name}.csv"
    for cache_root in (RUNTIME_CACHE_ROOT, LEGACY_CACHE_ROOT):
        if cache_root.exists():
            candidate_paths.extend(sorted(cache_root.rglob(pattern), key=lambda item: item.stat().st_mtime, reverse=True))

    seen: set[str] = set()
    for path in candidate_paths:
        path_key = str(path.resolve())
        if path_key in seen:
            continue
        seen.add(path_key)
        return path.resolve()
    return None


def _build_model_metrics_summary(rows: List[Dict[str, str]], source_csv: Path) -> Optional[Dict[str, Any]]:
    """从评估 CSV 行数据构建指标摘要（各指标的均值和末步值）。"""
    if not rows:
        return None

    def mean_for(key: str) -> Optional[float]:
        values = [_safe_metric_float(row.get(key)) for row in rows]
        numeric_values = [value for value in values if value is not None]
        if not numeric_values:
            return None
        return float(np.round(float(np.mean(numeric_values)), 6))

    last_row = rows[-1]
    summary = {
        "source_csv": str(source_csv),
        "num_horizons": len(rows),
        "averages": {
            "masked_mae": mean_for("masked_MAE"),
            "masked_rmse": mean_for("masked_RMSE"),
            "masked_mape": mean_for("masked_MAPE"),
            "r2": mean_for("R2"),
            "evar": mean_for("EVAR"),
        },
        "last_horizon": {
            "masked_mae": _safe_metric_float(last_row.get("masked_MAE")),
            "masked_rmse": _safe_metric_float(last_row.get("masked_RMSE")),
            "masked_mape": _safe_metric_float(last_row.get("masked_MAPE")),
            "r2": _safe_metric_float(last_row.get("R2")),
            "evar": _safe_metric_float(last_row.get("EVAR")),
        },
        "note": "说明：结果按测试集聚合，已降低零值附近 MAPE 波动的影响。",
    }
    return summary


def _load_model_metrics(model_name: str, dataset_name: str, weights_path: Path) -> Optional[Dict[str, Any]]:
    """加载模型评估指标（带 LRU 缓存，容量限制 _MODEL_METRICS_CACHE_LIMIT）。"""
    cache_key = f"{model_name}|{dataset_name}|{weights_path.resolve()}"
    if cache_key in MODEL_METRICS_CACHE:
        # 命中缓存，移动到末尾（LRU）
        MODEL_METRICS_CACHE.move_to_end(cache_key)
        return MODEL_METRICS_CACHE[cache_key]

    evaluation_csv = _find_evaluation_csv(model_name, dataset_name, weights_path)
    if evaluation_csv is None or not evaluation_csv.exists():
        MODEL_METRICS_CACHE[cache_key] = None
        # 容量超限时逐出最旧条目
        if len(MODEL_METRICS_CACHE) > _MODEL_METRICS_CACHE_LIMIT:
            MODEL_METRICS_CACHE.popitem(last=False)
        return None

    try:
        with evaluation_csv.open("r", encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
    except OSError:
        MODEL_METRICS_CACHE[cache_key] = None
        if len(MODEL_METRICS_CACHE) > _MODEL_METRICS_CACHE_LIMIT:
            MODEL_METRICS_CACHE.popitem(last=False)
        return None

    summary = _build_model_metrics_summary(rows, evaluation_csv)
    MODEL_METRICS_CACHE[cache_key] = summary
    # 容量超限逐出最旧条目
    if len(MODEL_METRICS_CACHE) > _MODEL_METRICS_CACHE_LIMIT:
        MODEL_METRICS_CACHE.popitem(last=False)
    return summary


def _export_runtime_dataset(
    runtime_dataset_name: str,
    merged_overrides: Dict[str, Any],
    generator_params: Dict[str, Any],
) -> Dict[str, Any]:
    """使用 TrafficGenerator 生成合成数据集并导出为标准文件格式。"""
    try:
        generator = TrafficGenerator(**generator_params)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid generator_params: {exc}") from exc

    input_window = int(merged_overrides.get("input_window", 12))
    output_window = int(merged_overrides.get("output_window", 12))
    load_external = bool(merged_overrides.get("load_external", True))
    scaler = str(merged_overrides.get("scaler", "standard"))
    ext_scaler = str(merged_overrides.get("ext_scaler", "standard"))

    exported_paths = generator.export_dataset_format(
        dataset_name=runtime_dataset_name,
        output_root=str(REPO_ROOT / "raw_data"),
        overwrite=True,
        load_external=load_external,
        input_window=input_window,
        output_window=output_window,
        scaler=scaler,
        ext_scaler=ext_scaler,
    )
    generated = generator.generate()
    return {
        "generator": generator,
        "generated": generated,
        "paths": exported_paths,
    }


def _build_runtime_args(merged_overrides: Dict[str, Any]) -> Dict[str, Any]:
    """构建运行时推理参数，强制 batch_size=1 且不缓存数据集。"""
    other_args = dict(merged_overrides)
    other_args["gpu"] = bool(other_args.get("gpu", False))
    other_args["cache_dataset"] = False
    other_args["batch_size"] = 1
    other_args["pad_with_last_sample"] = False
    other_args["saved_model"] = False
    return other_args


def _candidate_state_dict_variants(state_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """生成 state_dict 的前缀去除变体（module. / model. / module.model.），兼容不同训练框架。"""
    variants = [state_dict]
    if not all(isinstance(key, str) for key in state_dict.keys()):
        return variants
    keys = list(state_dict.keys())
    prefixes = []
    if any(key.startswith("module.model.") for key in keys):
        prefixes.append("module.model.")
    if any(key.startswith("module.") for key in keys):
        prefixes.append("module.")
    if any(key.startswith("model.") for key in keys):
        prefixes.append("model.")
    for prefix in prefixes:
        variants.append({key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)})
    return variants


def _extract_state_dict_from_checkpoint(checkpoint: Any) -> List[Dict[str, Any]]:
    """从 checkpoint 中提取 state_dict（支持元组/列表/嵌套字典/原始 state_dict）。"""
    candidates: List[Dict[str, Any]] = []
    if isinstance(checkpoint, (list, tuple)) and checkpoint:
        if isinstance(checkpoint[0], dict):
            candidates.append(checkpoint[0])
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model_state", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                candidates.append(value)
        if any(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            candidates.append(checkpoint)
    return candidates


def _load_weights(model: torch.nn.Module, weights_path: Path, strict: bool = True) -> str:
    """加载权重到模型，自动尝试多种 checkpoint 格式和 key 前缀变体。"""
    if not weights_path.exists():
        raise HTTPException(status_code=404, detail=f"Weights file not found: {weights_path}")

    # 安全加固：使用 weights_only=True 防止任意代码执行（PyTorch 2.0+）
    # 若权重文件包含自定义对象导致加载失败，可降级为 weights_only=False
    try:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception:
        LOGGER.warning("weights_only=True failed for %s, falling back to weights_only=False", weights_path)
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict_candidates = _extract_state_dict_from_checkpoint(checkpoint)
    if not state_dict_candidates:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported weights format in {weights_path}. Expected a raw state_dict, "
                "a {'model_state_dict': ...} checkpoint, or a tuple checkpoint."
            ),
        )

    load_errors: List[str] = []
    for state_dict in state_dict_candidates:
        for variant in _candidate_state_dict_variants(state_dict):
            try:
                model.load_state_dict(variant, strict=strict)
                return weights_path.suffix.lower() or "state_dict"
            except RuntimeError as exc:
                load_errors.append(str(exc))

    raise HTTPException(
        status_code=400,
        detail=(
            "Failed to load weights into the prediction model. "
            "This usually means the request config does not match the training-time model architecture. "
            f"Last load error: {load_errors[-1] if load_errors else 'unknown'}"
        ),
    )


def _get_last_batch(test_dataloader: Any) -> Any:
    """取测试 dataloader 的最后一个 batch。"""
    last_batch = None
    for batch in test_dataloader:
        last_batch = batch
    if last_batch is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "The generated dataset did not produce any inference samples. "
                "Increase num_days or reduce input_window/output_window."
            ),
        )
    return last_batch


def _predict_tensor(model_name: str, model: torch.nn.Module, batch: Any) -> torch.Tensor:
    """执行模型推理，返回预测张量。"""
    with torch.no_grad():
        model.eval()
        return model.predict(batch)


def _prediction_timestamps(generated: Dict[str, Any], output_window: int, slice_steps: int) -> List[str]:
    """提取预测步的时间戳列表（ISO 8601）。"""
    timestamps = generated["timestamps"][-output_window:]
    sliced = timestamps[:slice_steps]
    return [ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in sliced]


def _input_window_timestamps(generated: Dict[str, Any], input_window: int, output_window: int) -> List[str]:
    """提取输入窗口的时间戳列表。"""
    timestamps = generated["timestamps"][-(input_window + output_window): -output_window]
    return [ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in timestamps]


def _cleanup_runtime_dataset(dataset_dir: Path) -> None:
    """清理运行时数据集目录。"""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)


def _infer_horizon_steps(request: LLMDecisionRequest) -> int:
    """推断预测步数：优先从 predicted_series 形状推断，其次用 horizon_steps 参数。"""
    if request.predicted_series is not None:
        array = np.asarray(request.predicted_series, dtype=float)
        if array.ndim >= 1 and array.shape[0] > 0:
            return int(array.shape[0])
    if request.horizon_steps is not None and int(request.horizon_steps) > 0:
        return int(request.horizon_steps)
    return 2


def _peak_period_label(value: Any) -> str:
    """高峰时段标识转中文标签。"""
    raw_value = str(value or "当前时段").strip()
    return PEAK_PERIOD_LABELS.get(raw_value, raw_value or "当前时段")


def _localize_congestion_metrics(congestion_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """将拥堵指标中的英文字段本地化为中文。"""
    localized_metrics = dict(congestion_metrics)
    if "peak_period" in localized_metrics:
        localized_metrics["peak_period"] = _peak_period_label(localized_metrics.get("peak_period"))
    return localized_metrics


def _build_traffic_commander_prompt(
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
) -> Dict[str, str]:
    """构建发送给 LLM 的交通指挥提示词（system_prompt + user_prompt）。"""
    system_prompt = (
        "你是城市交通指挥调度专家。"
        "请根据短时拥堵指标，生成谨慎、可执行的交通疏导方案。"
        "优先考虑信号配时、潮汐车道、路径分流、重点路口值守、施工绕行和公交优先。"
        "只返回严格 JSON，不要使用 Markdown，也不要添加解释性前缀。"
        "JSON 必须包含 command_level、strategy_summary、action_plan、public_guidance、risk_controls 和 optimized_adjustments。"
        "除 JSON 字段名和 command_level 枚举值外，所有面向用户的文本值都必须使用简体中文，不要输出英文句子或英文栏目标签。"
        "速度单位写作“公里/小时”，流量单位写作“辆/小时”。"
        f"optimized_adjustments 必须是长度为 {horizon_steps} 的数组，"
        "每个值在 0.70 到 1.00 之间，表示对预测交通曲线的削减系数。"
    )
    user_prompt = (
        "当前拥堵指标 JSON：\n"
        f"{json.dumps(congestion_metrics, ensure_ascii=False, indent=2)}\n\n"
        "请生成交通管控策略，并为预测时段提供 optimized_adjustments。\n"
        "要求：\n"
        "1. command_level 只能是 green、yellow、orange、red 之一。\n"
        "2. strategy_summary 使用 3 到 5 句简体中文。\n"
        "3. action_plan、public_guidance、risk_controls 必须是简体中文字符串数组。\n"
        "4. optimized_adjustments 只能包含数字。\n"
        "5. 不要包含额外解释字段。"
    )
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }


def _estimate_congestion_score(congestion_metrics: Dict[str, Any]) -> float:
    """根据拥堵指标估算综合评分（0-100）。"""
    congestion_index = safe_float(congestion_metrics.get("congestion_index"), 0.0)
    avg_speed_kmh = safe_float(congestion_metrics.get("avg_speed_kmh"), 35.0)
    queue_length = safe_float(congestion_metrics.get("queue_length"), 0.0)
    saturation = safe_float(congestion_metrics.get("intersection_saturation"), 0.75)
    incident_count = safe_float(congestion_metrics.get("incident_count"), 0.0)
    delay_index = safe_float(congestion_metrics.get("delay_index"), 1.0)

    normalized_congestion = congestion_index * 10.0 if congestion_index <= 10 else congestion_index
    speed_penalty = max(0.0, (40.0 - avg_speed_kmh) / 40.0) * 100.0
    queue_penalty = min(queue_length / 6.0, 100.0)
    saturation_penalty = min(saturation, 1.5) / 1.5 * 100.0
    incident_penalty = min(incident_count * 12.0, 100.0)
    delay_penalty = max(0.0, delay_index - 1.0) * 35.0

    score = (
        0.28 * normalized_congestion
        + 0.22 * speed_penalty
        + 0.15 * queue_penalty
        + 0.15 * saturation_penalty
        + 0.10 * incident_penalty
        + 0.10 * delay_penalty
    )
    return float(max(0.0, min(score, 100.0)))


def _command_level_from_score(score: float) -> str:
    """根据评分确定响应等级：>=75 红，>=55 橙，>=35 黄，其余绿。"""
    if score >= 75.0:
        return "red"
    if score >= 55.0:
        return "orange"
    if score >= 35.0:
        return "yellow"
    return "green"


def _normalize_command_level(value: Any, score: Optional[float] = None) -> str:
    """将响应等级规范化为标准英文枚举（支持英文值、中文别名和评分推断）。"""
    command_level = str(value or "").strip().lower()
    if command_level in VALID_COMMAND_LEVELS:
        return command_level

    alias = COMMAND_LEVEL_ALIASES.get(str(value or "").strip())
    if alias is not None:
        return alias

    if score is not None:
        return _command_level_from_score(score)
    return "yellow"


def _command_level_label(command_level: Any) -> str:
    """响应等级转中文标签。"""
    normalized = _normalize_command_level(command_level)
    return COMMAND_LEVEL_LABELS.get(normalized, "黄色")


def _build_adjustments(score: float, horizon_steps: int) -> List[float]:
    """根据拥堵评分生成削减系数序列（拥堵越严重系数越低）。"""
    if score >= 75.0:
        start, end = 0.86, 0.80
    elif score >= 55.0:
        start, end = 0.91, 0.85
    elif score >= 35.0:
        start, end = 0.95, 0.90
    else:
        start, end = 0.98, 0.94

    if horizon_steps <= 1:
        return [round(start, 4)]
    return [round(float(v), 4) for v in np.linspace(start, end, horizon_steps)]


def _mock_traffic_commander_decision(
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
) -> Dict[str, Any]:
    """生成本地模拟的交通指挥决策（LLM 不可用时的容灾方案）。"""
    score = _estimate_congestion_score(congestion_metrics)
    command_level = _command_level_from_score(score)
    hotspots = congestion_metrics.get("hotspots") or congestion_metrics.get("hotspot_regions") or []
    if isinstance(hotspots, list):
        hotspot_text = "、".join(map(str, hotspots[:3])) if hotspots else "核心拥堵走廊"
    else:
        hotspot_text = str(hotspots)

    peak_period = _peak_period_label(congestion_metrics.get("peak_period", "当前时段"))
    incident_count = int(safe_float(congestion_metrics.get("incident_count"), 0))
    avg_speed_kmh = round(safe_float(congestion_metrics.get("avg_speed_kmh"), 35.0), 1)
    adjustments = _build_adjustments(score, horizon_steps)
    command_level_label = _command_level_label(command_level)

    strategy_summary = (
        f"{peak_period}整体拥堵评分为 {score:.1f}，建议启动{command_level_label}响应。"
        f"重点关注{hotspot_text}，当前平均速度约 {avg_speed_kmh} 公里/小时。"
        "通过信号配时优化、车道渠化和路径分流，削减高压走廊的峰值需求。"
        "如出现事故或异常排队，应优先保持主干路连续通行，并同步发布绕行提示。"
    )

    action_plan = [
        f"在{hotspot_text}周边启用自适应信号配时，将主方向绿信比提高 8% 至 15%。",
        "对汇入支路实施短时控流或分批放行，避免排队回溢。",
        "通过导航诱导屏、路侧屏和平台看板发布分流提示，引导车辆转向平行通道。",
    ]
    if incident_count > 0:
        action_plan.append(f"派出现场处置人员前往 {incident_count} 处事故或异常点位，快速清障并开展人工疏导。")
    else:
        action_plan.append("在过饱和路口增设临时路口引导，保持左转与直行相位有序放行。")

    public_guidance = [
        "建议社会车辆避开核心拥堵走廊，优先选择平行路线或错峰出行。",
        "保障公交优先通行，减少违法停车和临时占道。",
        "当排队长度超过路口范围时，提前一至两个路口发布绕行建议。",
    ]
    risk_controls = [
        "不要过度压缩支路放行时间，避免次干路形成新的拥堵点。",
        "对响应区域周边学校、医院和商业区保留必要通行能力。",
        "每 5 至 10 分钟复核关键指标；若速度未恢复，继续下调削减系数并扩大分流范围。",
    ]

    return {
        "command_level": command_level,
        "strategy_summary": strategy_summary,
        "action_plan": action_plan,
        "public_guidance": public_guidance,
        "risk_controls": risk_controls,
        "optimized_adjustments": adjustments,
        "score": round(score, 2),
    }


def _env_flag(name: str, default: bool = False) -> bool:
    """读取环境变量并解析为布尔值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _mask_secret(secret: str) -> str:
    """对 API Key 等敏感字符串脱敏。"""
    cleaned = secret.strip()
    if not cleaned:
        return "(unset)"

    prefix_len = 7 if cleaned.startswith("sk-") and len(cleaned) > 11 else min(4, len(cleaned))
    suffix_len = 4 if len(cleaned) > prefix_len + 4 else max(0, len(cleaned) - prefix_len)
    if suffix_len <= 0:
        return f"{cleaned[:prefix_len]}***"
    return f"{cleaned[:prefix_len]}***{cleaned[-suffix_len:]}"


def _strip_markdown_code_fence(text: str) -> str:
    """去除 Markdown 代码围栏标记。"""
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned

    lines = cleaned.splitlines()
    if lines:
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _normalize_string_list(value: Any, fallback: List[str]) -> List[str]:
    """将值规范化为字符串列表，为空则返回 fallback。"""
    if isinstance(value, list):
        normalized = [str(item).strip() for item in value if str(item).strip()]
        if normalized:
            return normalized
    elif isinstance(value, str) and value.strip():
        return [value.strip()]
    return fallback


def _normalize_adjustments(adjustments: Any, horizon_steps: int) -> List[float]:
    """规范化调整系数数组：裁剪到 [0.7, 1.0]，不足时用末值填充。"""
    if not isinstance(adjustments, list) or not adjustments:
        raise HTTPException(
            status_code=502,
            detail="LLM response is missing a valid optimized_adjustments array.",
        )

    normalized: List[float] = []
    for item in adjustments:
        try:
            value = float(item)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"LLM returned a non-numeric adjustment value: {item!r}",
            ) from exc
        normalized.append(round(float(max(0.7, min(1.0, value))), 4))

    if len(normalized) < horizon_steps:
        normalized.extend([normalized[-1]] * (horizon_steps - len(normalized)))
    return normalized[:horizon_steps]


def _normalize_llm_decision_payload(payload: Any, horizon_steps: int) -> Dict[str, Any]:
    """规范化 LLM 返回的决策结果（解析 JSON 并校验各字段）。"""
    if isinstance(payload, str):
        payload = _strip_markdown_code_fence(payload)
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"LLM response was not valid JSON: {exc}",
            ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502,
            detail="LLM response content must be a JSON object.",
        )

    score = payload.get("score")
    try:
        normalized_score = float(score) if score is not None else None
        if normalized_score is not None and not np.isfinite(normalized_score):
            normalized_score = None
    except (TypeError, ValueError):
        normalized_score = None

    command_level = _normalize_command_level(payload.get("command_level"), normalized_score)

    strategy_summary = str(
        payload.get("strategy_summary")
        or "建议采取分阶段、分区域管控，优先保持主干路连续通行，并同步发布分流引导。"
    ).strip()

    return {
        "command_level": command_level,
        "strategy_summary": strategy_summary,
        "action_plan": _normalize_string_list(
            payload.get("action_plan"),
            ["优化主干路信号配时，并对最拥堵走廊实施动态分流。"],
        ),
        "public_guidance": _normalize_string_list(
            payload.get("public_guidance"),
            ["建议社会车辆避开拥堵走廊，选择平行路线或错峰出行。"],
        ),
        "risk_controls": _normalize_string_list(
            payload.get("risk_controls"),
            ["每 5 至 10 分钟复核拥堵指标，避免将瓶颈转移到次级路网。"],
        ),
        "optimized_adjustments": _normalize_adjustments(
            payload.get("optimized_adjustments"),
            horizon_steps,
        ),
        "score": round(normalized_score, 2) if normalized_score is not None else None,
    }


def _build_llm_request_payload(prompt_package: Dict[str, str], model_name: str) -> Dict[str, Any]:
    """构建 LLM API 请求体。"""
    return {
        "model": model_name,
        "messages": [
            {"role": "system", "content": prompt_package["system_prompt"]},
            {"role": "user", "content": prompt_package["user_prompt"]},
        ],
        "temperature": 0.2,
    }


def _build_mock_llm_result(
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
    model_name: str,
    api_key_configured: bool,
    *,
    provider: str,
    is_fallback: bool,
    fallback_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """构建模拟 LLM 调用结果（容灾降级或强制模拟模式）。"""
    result = {
        "provider": provider,
        "model": model_name,
        "api_key_configured": api_key_configured,
        "decision": _mock_traffic_commander_decision(congestion_metrics, horizon_steps),
        "is_fallback": is_fallback,
    }
    if fallback_reason:
        result["fallback_reason"] = fallback_reason
    return result


def _call_llm_provider(
    *,
    provider_label: str,
    api_key: str,
    model_name: str,
    api_url: str,
    timeout_seconds: int,
    prompt_package: Dict[str, str],
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
) -> Dict[str, Any]:
    """调用指定 LLM 提供商 API（使用 httpx 连接池 + 指数退避重试），失败时自动降级为本地模拟决策。"""
    import httpx

    masked_api_key = _mask_secret(api_key)
    payload = _build_llm_request_payload(prompt_package, model_name)
    STRUCTLOG_LOGGER.info(
        "llm_api_call",
        provider=provider_label,
        model=model_name,
        url=api_url,
        timeout_seconds=timeout_seconds,
        api_key_masked=masked_api_key,
    )

    max_retries = 3
    fallback_reason = ""

    for attempt in range(max_retries):
        start_time = time.time()
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=10.0)) as client:
                response = client.post(
                    api_url,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                )
                response.raise_for_status()

            elapsed_ms = (time.time() - start_time) * 1000
            STRUCTLOG_LOGGER.info(
                "llm_api_success",
                provider=provider_label,
                model=model_name,
                elapsed_ms=round(elapsed_ms, 0),
                attempt=attempt + 1,
                max_retries=max_retries,
            )

            response_json = response.json()
            choices = response_json.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"{provider_label} API returned no choices: {response_json}")

            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            if not isinstance(message, dict):
                raise ValueError(f"{provider_label} API returned an invalid message payload: {choices[0]}")

            content = message.get("content")
            decision = _normalize_llm_decision_payload(content, horizon_steps)
            return {
                "provider": provider_label.lower(),
                "model": str(response_json.get("model") or model_name),
                "api_key_configured": True,
                "decision": decision,
                "is_fallback": False,
            }
        except httpx.HTTPStatusError as exc:
            elapsed_ms = (time.time() - start_time) * 1000
            status_code = exc.response.status_code
            error_body = exc.response.text[:400] if exc.response.text else ""
            fallback_reason = f"{provider_label} API HTTP {status_code}: {error_body}"

            # 仅对 5xx 错误重试，4xx 错误直接失败
            if status_code < 500 or attempt == max_retries - 1:
                STRUCTLOG_LOGGER.warning(
                    "llm_api_http_error",
                    provider=provider_label,
                    model=model_name,
                    status_code=status_code,
                    elapsed_ms=round(elapsed_ms, 0),
                    error_body=error_body,
                    attempt=attempt + 1,
                    max_retries=max_retries,
                )
                break
            STRUCTLOG_LOGGER.info(
                "llm_api_retry",
                provider=provider_label,
                model=model_name,
                retry_after_seconds=2 ** attempt,
                attempt=attempt + 1,
                max_retries=max_retries,
            )
            time.sleep(2 ** attempt)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout) as exc:
            elapsed_ms = (time.time() - start_time) * 1000
            fallback_reason = f"Failed to reach {provider_label} API: {exc}"

            if attempt == max_retries - 1:
                STRUCTLOG_LOGGER.warning(
                    "llm_api_connection_failed",
                    provider=provider_label,
                    model=model_name,
                    elapsed_ms=round(elapsed_ms, 0),
                    error=str(exc),
                    error_type=type(exc).__name__,
                    attempt=attempt + 1,
                    max_retries=max_retries,
                )
                break
            STRUCTLOG_LOGGER.info(
                "llm_api_retry_connection",
                provider=provider_label,
                model=model_name,
                retry_after_seconds=2 ** attempt,
                attempt=attempt + 1,
                max_retries=max_retries,
            )
            time.sleep(2 ** attempt)
        except HTTPException as exc:
            fallback_reason = f"{provider_label} response parse failed: {exc.detail}"
            break
        except json.JSONDecodeError as exc:
            fallback_reason = f"{provider_label} API returned invalid JSON: {exc}"
            break
        except Exception as exc:
            fallback_reason = f"Unexpected {provider_label} API error: {type(exc).__name__}: {exc}"
            break

    STRUCTLOG_LOGGER.warning(
        "llm_api_fallback_to_mock",
        provider=provider_label,
        model=model_name,
        api_key_masked=masked_api_key,
        fallback_reason=fallback_reason,
    )
    return _build_mock_llm_result(
        congestion_metrics,
        horizon_steps,
        model_name,
        bool(api_key),
        provider=f"{provider_label.lower()}-mock-fallback",
        is_fallback=True,
        fallback_reason=f"{provider_label} 接口调用失败，已切换为本地交通指挥容灾决策。",
    )


def _call_llm_api(
    prompt_package: Dict[str, str],
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
) -> Dict[str, Any]:
    """LLM API 调用入口：按优先级尝试 DeepSeek / 通义千问，均失败则降级为本地模拟。"""
    deepseek_api_key = _get_setting("DEEPSEEK_API_KEY", "").strip()
    deepseek_model = _get_setting("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL).strip() or DEFAULT_DEEPSEEK_MODEL
    deepseek_api_url = _get_setting("DEEPSEEK_API_URL", DEFAULT_DEEPSEEK_API_URL).strip() or DEFAULT_DEEPSEEK_API_URL
    deepseek_timeout = _get_int_setting("DEEPSEEK_TIMEOUT_SECONDS", 30, minimum=5)

    qwen_api_key = _get_setting("QWEN_API_KEY", "").strip()
    qwen_model = _get_setting("QWEN_MODEL", DEFAULT_QWEN_MODEL).strip() or DEFAULT_QWEN_MODEL
    qwen_api_url = _get_setting("QWEN_API_URL", DEFAULT_QWEN_API_URL).strip() or DEFAULT_QWEN_API_URL
    qwen_timeout = _get_int_setting("QWEN_TIMEOUT_SECONDS", 30, minimum=5)

    preferred_provider = _get_setting("LLM_PROVIDER", "deepseek").strip().lower()

    if _env_flag("LLM_FORCE_MOCK", default=False) or _env_flag("QWEN_FORCE_MOCK", default=False):
        LOGGER.warning(
            "LLM_FORCE_MOCK is enabled; using mock traffic commander decision."
        )
        active_model = deepseek_model if preferred_provider == "deepseek" else qwen_model
        active_key = deepseek_api_key if preferred_provider == "deepseek" else qwen_api_key
        return _build_mock_llm_result(
            congestion_metrics,
            horizon_steps,
            active_model,
            bool(active_key),
            provider="llm-mock",
            is_fallback=False,
        )

    provider_candidates = [
        {
            "name": "DeepSeek",
            "enabled": bool(deepseek_api_key),
            "api_key": deepseek_api_key,
            "model": deepseek_model,
            "api_url": deepseek_api_url,
            "timeout": deepseek_timeout,
        },
        {
            "name": "Qwen",
            "enabled": bool(qwen_api_key),
            "api_key": qwen_api_key,
            "model": qwen_model,
            "api_url": qwen_api_url,
            "timeout": qwen_timeout,
        },
    ]
    if preferred_provider == "qwen":
        provider_candidates = [provider_candidates[1], provider_candidates[0]]

    for provider in provider_candidates:
        if provider["enabled"]:
            return _call_llm_provider(
                provider_label=str(provider["name"]),
                api_key=str(provider["api_key"]),
                model_name=str(provider["model"]),
                api_url=str(provider["api_url"]),
                timeout_seconds=int(provider["timeout"]),
                prompt_package=prompt_package,
                congestion_metrics=congestion_metrics,
                horizon_steps=horizon_steps,
            )

    masked_deepseek_key = _mask_secret(deepseek_api_key)
    masked_qwen_key = _mask_secret(qwen_api_key)
    if not deepseek_api_key and not qwen_api_key:
        fallback_reason = (
            "未配置外部大模型 API Key，服务已切换为本地交通指挥容灾决策。"
        )
        LOGGER.warning("%s deepseek_key=%s qwen_key=%s", fallback_reason, masked_deepseek_key, masked_qwen_key)
        return _build_mock_llm_result(
            congestion_metrics,
            horizon_steps,
            deepseek_model,
            False,
            provider="llm-mock-fallback",
            is_fallback=True,
            fallback_reason=fallback_reason,
        )
    return _build_mock_llm_result(
        congestion_metrics,
        horizon_steps,
        deepseek_model,
        False,
        provider="llm-mock-fallback",
        is_fallback=True,
        fallback_reason="没有可用的大模型服务，已切换为本地交通指挥容灾决策。",
    )


def _build_strategy_text(decision: Dict[str, Any]) -> str:
    """将结构化决策结果转为可读的中文策略文本。"""
    def join_items(items: Any) -> str:
        if not isinstance(items, list):
            return ""
        normalized_items = [
            str(item).strip().rstrip("。；;")
            for item in items
            if str(item).strip()
        ]
        if not normalized_items:
            return ""
        return "；".join(normalized_items) + "。"

    lines = [
        f"响应等级：{_command_level_label(decision.get('command_level'))}",
        f"策略摘要：{decision['strategy_summary']}",
        "行动方案：" + join_items(decision.get("action_plan", [])),
        "公众引导：" + join_items(decision.get("public_guidance", [])),
        "风险控制：" + join_items(decision.get("risk_controls", [])),
    ]
    return "\n".join(lines)


def _apply_adjustments_to_series(predicted_series: Any, adjustments: List[float]) -> Optional[List[Any]]:
    """将调整系数应用于预测序列：optimized[t] = predicted[t] * adjustments[t]。"""
    if predicted_series is None:
        return None
    try:
        series = np.asarray(predicted_series, dtype=float)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="predicted_series must be a numeric JSON array if you want the backend to compute optimized_curve.",
        )

    if series.ndim == 0:
        raise HTTPException(status_code=400, detail="predicted_series must be at least 1-dimensional.")
    if series.shape[0] != len(adjustments):
        raise HTTPException(
            status_code=400,
            detail=(
                f"predicted_series first dimension ({series.shape[0]}) must match "
                f"optimized_adjustments length ({len(adjustments)})."
            ),
        )

    factors = np.asarray(adjustments, dtype=float)
    reshape_dims = (len(adjustments),) + (1,) * (series.ndim - 1)
    optimized = series * factors.reshape(reshape_dims)
    return np.round(optimized, 6).tolist()


def _predict_with_runtime_dataset(
    request: PredictRequest,
    model_name: str,
    weights_path: Path,
    merged_overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """使用运行时生成的数据集进行预测（遗留模式）。"""
    auto_created_runtime_dataset = request.runtime_dataset_name is None
    runtime_dataset_name = _build_runtime_dataset_name(request)
    runtime_dataset_dir: Optional[Path] = None

    try:
        runtime_artifacts = _export_runtime_dataset(
            runtime_dataset_name=runtime_dataset_name,
            merged_overrides=merged_overrides,
            generator_params=request.generator_params,
        )
        runtime_dataset_dir = Path(runtime_artifacts["paths"]["dataset_dir"])
        generated = runtime_artifacts["generated"]

        other_args = _build_runtime_args(merged_overrides)
        config = ConfigParser(
            task="traffic_state_pred",
            model=model_name,
            dataset=runtime_dataset_name,
            config_file=None,
            saved_model=False,
            train=False,
            other_args=other_args,
        )
        dataset = get_dataset(config)
        _, _, test_dataloader = dataset.get_data()
        data_feature = dataset.get_data_feature()
        model = get_model(config, data_feature)
        weight_format = _load_weights(model, weights_path)

        last_batch = _get_last_batch(test_dataloader)
        device = config.get("device", torch.device("cpu"))
        last_batch.to_tensor(device)
        prediction = _predict_tensor(model_name, model, last_batch)

        output_dim = int(data_feature.get("output_dim", 1))
        scaler = data_feature.get("scaler")
        prediction = prediction[..., :output_dim]
        if scaler is not None:
            prediction = scaler.inverse_transform(prediction)

        prediction_np = prediction.squeeze(0).detach().cpu().numpy()
        total_steps = prediction_np.shape[0]

        if request.single_step:
            slice_steps = 1
            prediction_np = prediction_np[0]
        else:
            slice_steps = total_steps
            if request.horizon_steps is not None:
                slice_steps = max(1, min(int(request.horizon_steps), total_steps))
                prediction_np = prediction_np[:slice_steps]

        if output_dim == 1:
            prediction_np = prediction_np.squeeze(-1)

        input_window = int(config.get("input_window", merged_overrides.get("input_window", 12)))
        output_window = int(config.get("output_window", merged_overrides.get("output_window", total_steps)))

        return {
            "success": True,
            "service_mode": "runtime_dataset_legacy",
            "cache_hit": False,
            "model_name": model_name,
            "dataset_name": runtime_dataset_name,
            "weights_path": str(weights_path),
            "weights_format": weight_format,
            "runtime_dataset_name": runtime_dataset_name,
            "runtime_dataset_dir": str(runtime_dataset_dir) if request.keep_runtime_dataset else None,
            "single_step": request.single_step,
            "prediction_timestamps": _prediction_timestamps(generated, output_window, slice_steps),
            "input_window_timestamps": _input_window_timestamps(generated, input_window, output_window),
            "num_nodes": int(data_feature.get("num_nodes", 0)),
            "output_dim": output_dim,
            "predictions": prediction_np.tolist(),
            "actual_series": None,
            "historical_input_series": None,
            "kpi_snapshot": None,
            "spatial_heatmap": [],
            "hotspot_labels": [],
            "model_metrics": _load_model_metrics(model_name, request.dataset_name or runtime_dataset_name, weights_path),
        }
    finally:
        if runtime_dataset_dir is not None and auto_created_runtime_dataset and not request.keep_runtime_dataset:
            _cleanup_runtime_dataset(runtime_dataset_dir)


def _predict_with_persistent_engine(
    request: PredictRequest,
    model_name: str,
    weights_path: Path,
    merged_overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """使用持久化引擎进行预测（首次加载后跨请求复用）。"""
    dataset_name = (request.dataset_name or DEFAULT_PERSISTENT_DATASET).strip() or DEFAULT_PERSISTENT_DATASET
    engine = ENGINE_MANAGER.get_engine(
        model_name=model_name,
        dataset_name=dataset_name,
        weights_path=weights_path,
        merged_overrides=merged_overrides,
        load_weights_fn=_load_weights,
    )
    return engine.predict(
        scenario_params=request.generator_params,
        traffic_context=request.traffic_context,
        sample_offset=request.sample_offset,
        horizon_steps=request.horizon_steps,
        single_step=request.single_step,
    ) | {"model_metrics": _load_model_metrics(model_name, dataset_name, weights_path)}


# 启动时间戳（用于计算 uptime）
import time
_START_TIME = time.time()


@app.get("/api/health", tags=["系统"])
def health_check() -> Dict[str, Any]:
    """健康检查端点（liveness probe）。"""
    return {
        "status": "healthy",
        "version": "0.1.0",
        "uptime_seconds": round(time.time() - _START_TIME, 1),
    }


@app.get("/api/ready", tags=["系统"])
def readiness_check() -> Dict[str, Any]:
    """就绪探针（readiness probe）：检查模型是否已预加载完成。"""
    from my_traffic_system.persistent_inference import PersistentEngineManager
    loaded_count = ENGINE_MANAGER.loaded_count() if hasattr(ENGINE_MANAGER, 'loaded_count') else 0
    is_ready = loaded_count > 0
    return {
        "status": "ready" if is_ready else "not_ready",
        "models_loaded": loaded_count,
    }


@app.get("/metrics", tags=["系统"])
def metrics() -> Dict[str, Any]:
    """Prometheus 指标端点（简化版）。"""
    import psutil
    
    # 系统指标
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    
    # 应用指标
    uptime_seconds = round(time.time() - _START_TIME, 1)
    loaded_models = ENGINE_MANAGER.loaded_count() if hasattr(ENGINE_MANAGER, 'loaded_count') else 0
    
    # 持久化指标
    from my_traffic_system.persistence import DB_PATH
    db_size_mb = DB_PATH.stat().st_size / (1024 * 1024) if DB_PATH.exists() else 0
    
    return {
        "uptime_seconds": uptime_seconds,
        "models_loaded": loaded_models,
        "system": {
            "cpu_percent": cpu_percent,
            "memory_total_gb": round(memory.total / (1024**3), 2),
            "memory_used_gb": round(memory.used / (1024**3), 2),
            "memory_percent": memory.percent,
            "disk_total_gb": round(disk.total / (1024**3), 2),
            "disk_used_gb": round(disk.used / (1024**3), 2),
            "disk_percent": disk.percent,
        },
        "database": {
            "size_mb": round(db_size_mb, 2),
            "path": str(DB_PATH),
        },
        "cache": {
            "metrics_cache_size": len(MODEL_METRICS_CACHE),
            "metrics_cache_limit": _MODEL_METRICS_CACHE_LIMIT,
        },
    }


@app.post("/api/predict", tags=["预测"])
@limiter.limit("30/minute")
def predict(request: Request, body: PredictRequest) -> Dict[str, Any]:
    """交通流量预测：按模型名选择持久化引擎或运行时数据集模式。"""
    model_name = _normalize_model_name(body.model_name)
    weights_path = _resolve_user_path(body.weights_path)

    config_overrides = _load_optional_config_json(body.config_json_path)
    merged_overrides = {**config_overrides, **body.runtime_overrides}

    try:
        if model_name in PERSISTENT_MODELS:
            response = _predict_with_persistent_engine(body, model_name, weights_path, merged_overrides)
        else:
            response = _predict_with_runtime_dataset(body, model_name, weights_path, merged_overrides)
        _persist_prediction_async(body, response)
        return response
    except HTTPException:
        raise
    except Exception as exc:
        STRUCTLOG_LOGGER.exception(
            "prediction_request_failed",
            model=model_name,
            weights_path=str(weights_path),
            error=str(exc),
            error_type=type(exc).__name__,
        )
        try:
            record_service_log("predict_request", "ERROR", f"Prediction failed: {exc}")
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.get("/api/history", tags=["历史"])
@limiter.limit("60/minute")
def history(request: Request, limit: int = 12) -> Dict[str, Any]:
    """历史记录查询，返回预测/决策/日志三类记录。"""
    try:
        return {
            "success": True,
            **query_history_records(limit),
        }
    except Exception as exc:
        STRUCTLOG_LOGGER.exception(
            "history_request_failed",
            error=str(exc),
            error_type=type(exc).__name__,
        )
        try:
            record_service_log("history_request", "ERROR", f"History query failed: {exc}")
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"History query failed: {exc}") from exc


@app.post("/api/llm_decision", tags=["决策"])
@limiter.limit("20/minute")
def llm_decision(request: Request, body: LLMDecisionRequest) -> Dict[str, Any]:
    """LLM 交通指挥决策：根据拥堵指标生成管控策略和优化调整系数。"""
    congestion_metrics = _localize_congestion_metrics(body.congestion_metrics or {})
    horizon_steps = _infer_horizon_steps(body)
    prompt_package = _build_traffic_commander_prompt(congestion_metrics, horizon_steps)
    
    STRUCTLOG_LOGGER.info(
        "llm_decision_request",
        horizon_steps=horizon_steps,
        congestion_score=congestion_metrics.get("congestion_index"),
        peak_period=congestion_metrics.get("peak_period"),
    )
    
    llm_result = _call_llm_api(prompt_package, congestion_metrics, horizon_steps)
    decision = dict(llm_result["decision"])
    strategy_text = _build_strategy_text(decision)
    optimized_adjustments = decision["optimized_adjustments"]
    optimized_curve = _apply_adjustments_to_series(body.predicted_series, optimized_adjustments)

    STRUCTLOG_LOGGER.info(
        "llm_decision_completed",
        provider=llm_result["provider"],
        model=llm_result["model"],
        command_level=decision["command_level"],
        score=decision.get("score"),
        is_fallback=llm_result.get("is_fallback", False),
    )

    response = {
        "success": True,
        "llm_provider": llm_result["provider"],
        "llm_model": llm_result["model"],
        "api_key_configured": llm_result["api_key_configured"],
        "is_fallback": llm_result.get("is_fallback", False),
        "strategy_text": strategy_text,
        "structured_strategy": {
            "command_level": decision["command_level"],
            "strategy_summary": decision["strategy_summary"],
            "action_plan": decision.get("action_plan", []),
            "public_guidance": decision.get("public_guidance", []),
            "risk_controls": decision.get("risk_controls", []),
            "score": decision.get("score"),
        },
        "optimized_adjustments": optimized_adjustments,
        "optimized_curve": optimized_curve,
        "recharts_hint": {
            "line_name": "AI优化策略",
            "line_color": "#22c55e",
            "formula": "optimized_curve[t] = original_prediction[t] * optimized_adjustments[t]",
        },
    }
    if llm_result.get("fallback_reason"):
        response["fallback_reason"] = llm_result["fallback_reason"]
    if body.include_prompt_preview:
        response["prompt_preview"] = prompt_package
    _persist_decision_async(body, response)
    return response


@app.post("/api/datasets/import", tags=["数据管理"])
@limiter.limit("5/minute")
async def import_dataset(
    request: Request,
    dataset_name: str = Form(...),
    geo_file: UploadFile = File(...),
    rel_file: UploadFile = File(...),
    dyna_file: UploadFile = File(...),
) -> Dict[str, Any]:
    """数据集导入：上传 .geo/.rel/.dyna 文件并自动生成 config.json。"""
    name = dataset_name.strip()
    if not name or not all(c.isalnum() or c in "_-" for c in name):
        raise HTTPException(status_code=400, detail="数据集名称仅允许字母、数字、下划线和短横线。")
    if name.upper() == "PEMSD4":
        raise HTTPException(status_code=400, detail="PEMSD4 为内置数据集，请使用其他名称。")

    dataset_dir = REPO_ROOT / "raw_data" / name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    saved_files: Dict[str, Any] = {}
    line_counts: Dict[str, int] = {}

    for suffix, upload in [("geo", geo_file), ("rel", rel_file), ("dyna", dyna_file)]:
        expected_name = f"{name}.{suffix}"
        target = dataset_dir / expected_name
        try:
            content = await upload.read()
            target.write_bytes(content)
            saved_files[suffix] = str(target)
            line_counts[suffix] = content.count(b"\n")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"保存 {suffix} 文件失败：{exc}") from exc

    dyna_header = ""
    try:
        first_line = (dataset_dir / f"{name}.dyna").read_text(encoding="utf-8").split("\n")[0]
        dyna_header = first_line.strip()
    except Exception:
        pass

    header_cols = [c.strip() for c in dyna_header.split(",") if c.strip()] if dyna_header else []
    data_col = [c for c in header_cols if c not in ("dyna_id", "type", "time", "entity_id")]

    config = {
        "geo_file": name,
        "rel_file": name,
        "dyna_file": name,
        "data_files": name,
        "output_dim": 1,
        "time_intervals": 300,
        "weight_col": "cost",
        "data_col": data_col[:1] if data_col else ["traffic_flow"],
        "init_weight_inf_or_zero": "zero",
        "set_weight_link_or_dist": "link",
        "calculate_weight_adj": False,
        "bidir_adj_mx": False,
        "input_window": 12,
        "output_window": 12,
        "train_rate": 0.7,
        "eval_rate": 0.1,
        "scaler": "standard",
    }
    config_path = dataset_dir / "config.json"
    try:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"生成 config.json 失败：{exc}") from exc

    LOGGER.info("Dataset imported: name=%s dir=%s lines=%s", name, dataset_dir, line_counts)

    return {
        "success": True,
        "dataset_name": name,
        "dataset_dir": str(dataset_dir),
        "files": saved_files,
        "line_counts": line_counts,
        "data_col": config["data_col"],
    }


# 优雅关机配置
_SHUTDOWN_TIMEOUT_SECONDS = 30  # 关机超时时间（秒）
_is_shutting_down = False


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭时执行清理操作。"""
    global _is_shutting_down
    _is_shutting_down = True
    STRUCTLOG_LOGGER.info("shutdown_started", timeout_seconds=_SHUTDOWN_TIMEOUT_SECONDS)
    
    # 关闭持久化线程池
    _PERSIST_POOL.shutdown(wait=True)
    STRUCTLOG_LOGGER.info("persist_pool_shutdown")
    
    # 关闭持久化引擎管理器
    if hasattr(ENGINE_MANAGER, 'shutdown'):
        ENGINE_MANAGER.shutdown()
        STRUCTLOG_LOGGER.info("engine_manager_shutdown")
    
    STRUCTLOG_LOGGER.info("shutdown_completed")


def _signal_handler(signum, frame):
    """信号处理器（SIGTERM/SIGINT）。"""
    STRUCTLOG_LOGGER.info("signal_received", signal=signum, action="graceful_shutdown")
    # uvicorn 会处理实际的关闭逻辑


# 注册信号处理器（仅在主线程中）
import signal
import threading
if threading.current_thread() is threading.main_thread():
    try:
        signal.signal(signal.SIGTERM, _signal_handler)
        signal.signal(signal.SIGINT, _signal_handler)
        STRUCTLOG_LOGGER.info("signal_handlers_registered", signals=["SIGTERM", "SIGINT"])
    except (OSError, ValueError) as exc:
        STRUCTLOG_LOGGER.warning("signal_handler_registration_failed", error=str(exc))


def is_shutting_down() -> bool:
    """检查应用是否正在关闭。"""
    return _is_shutting_down


# 直接运行时启动 uvicorn 服务器
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("MY_TRAFFIC_API_HOST", "0.0.0.0")
    port = int(os.getenv("MY_TRAFFIC_API_PORT", "8000"))
    uvicorn.run("my_traffic_system.api_server:app", host=host, port=port, reload=False)
