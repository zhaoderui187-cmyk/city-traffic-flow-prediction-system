"""
交通预测与决策分析 API 服务器模块。

本模块基于 FastAPI 构建 Web 服务，为前端客户端提供以下核心能力：
1. 交通流量预测（/api/predict）：支持持久化引擎模式（AGCRN + PEMSD4）和
   运行时动态数据集模式，加载 PyTorch 模型权重后进行推理。
2. LLM 交通指挥决策（/api/llm_decision）：调用 DeepSeek / 通义千问等大语言模型，
   根据拥堵指标生成交通管控策略、行动方案和优化调整系数；若 LLM 不可用则
   自动降级为本地模拟决策。
3. 历史记录查询（/api/history）：返回持久化存储的预测记录、决策记录和服务日志。

配置优先级：环境变量 > local_settings.json 文件 > 代码默认值。
"""
from __future__ import annotations

import csv
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request
from uuid import uuid4

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from my_traffic_system.data_generator import TrafficGenerator
from my_traffic_system.engine import (
    ConfigParser,
    LEGACY_CACHE_ROOT,
    REPO_ROOT,
    RUNTIME_CACHE_ROOT,
    get_dataset,
    get_model,
)
from my_traffic_system.persistence import (
    query_history_records,
    record_decision,
    record_prediction,
    record_service_log,
)
from my_traffic_system.persistent_inference import PersistentEngineManager


# 模块级日志记录器
LOGGER = logging.getLogger("my_traffic_system.api_server")
if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

# 当前支持的模型名称集合
SUPPORTED_MODELS = {"AGCRN"}
# 使用持久化推理引擎的模型集合（避免每次请求重新加载数据集）
PERSISTENT_MODELS = {"AGCRN"}
# 默认使用的持久化数据集
DEFAULT_PERSISTENT_DATASET = "PEMSD4"
# DeepSeek 大模型默认配置
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"
DEFAULT_DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
# 通义千问大模型默认配置
DEFAULT_QWEN_MODEL = "qwen-plus"
DEFAULT_QWEN_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
# 本地设置文件路径，用于覆盖环境变量
LOCAL_SETTINGS_PATH = REPO_ROOT / "my_traffic_system" / "local_settings.json"
# 运行时配置中不允许用户覆盖的保留键名
RESERVED_CONFIG_KEYS = {"task", "model", "dataset", "saved_model", "train", "exp_id"}
# 交通指挥响应等级（英文枚举值）
VALID_COMMAND_LEVELS = {"green", "yellow", "orange", "red"}
# 响应等级对应的中文标签
COMMAND_LEVEL_LABELS = {
    "green": "绿色",
    "yellow": "黄色",
    "orange": "橙色",
    "red": "红色",
}
# 中文/别名到英文响应等级的映射表
COMMAND_LEVEL_ALIASES = {
    "绿色": "green",
    "绿": "green",
    "正常": "green",
    "黄色": "yellow",
    "黄": "yellow",
    "关注": "yellow",
    "橙色": "orange",
    "橙": "orange",
    "严重": "orange",
    "红色": "red",
    "红": "red",
    "最高": "red",
}
# 高峰时段英文标识到中文的映射表
PEAK_PERIOD_LABELS = {
    "morning_peak": "早高峰",
    "evening_peak": "晚高峰",
    "night_window": "夜间时段",
    "flat_period": "平峰时段",
}
# 持久化推理引擎管理器（单例，跨请求复用已加载的模型和数据集）
ENGINE_MANAGER = PersistentEngineManager()
# 模型评估指标缓存，避免重复读取 CSV 文件
MODEL_METRICS_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}
# 本地设置文件的内存缓存及其最后修改时间戳
LOCAL_SETTINGS_CACHE: Optional[Dict[str, Any]] = None
LOCAL_SETTINGS_MTIME: Optional[float] = None


def _persist_prediction_nonblocking(request: PredictRequest, response: Dict[str, Any]) -> None:
    """将预测请求和响应持久化到数据库（非阻塞，异常不中断主流程）。"""
    try:
        record_id = record_prediction(request.model_dump(), response)
        response["prediction_record_id"] = record_id
    except Exception as exc:
        LOGGER.warning("Failed to persist prediction record: %s", exc)
        try:
            record_service_log("prediction_persistence", "WARNING", f"Failed to persist prediction: {exc}")
        except Exception:
            return


def _persist_decision_nonblocking(request: LLMDecisionRequest, response: Dict[str, Any]) -> None:
    """将 LLM 决策请求和响应持久化到数据库（非阻塞，异常不中断主流程）。"""
    try:
        record_id = record_decision(request.model_dump(), response)
        response["decision_record_id"] = record_id
    except Exception as exc:
        LOGGER.warning("Failed to persist decision record: %s", exc)
        try:
            record_service_log("decision_persistence", "WARNING", f"Failed to persist decision: {exc}")
        except Exception:
            return


def _load_local_settings() -> Dict[str, Any]:
    """
    加载本地设置文件（local_settings.json）并缓存。

    通过文件修改时间戳判断是否需要重新读取，避免每次请求都解析文件。
    支持 UTF-8 编码（含 BOM）。
    """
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
    """
    获取配置项的值，优先级：环境变量 > local_settings.json > 默认值。

    Args:
        name: 配置项名称
        default: 默认值
    Returns:
        配置项的字符串值
    """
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
    """清除本地设置缓存，下次读取时将重新加载文件。"""
    global LOCAL_SETTINGS_CACHE, LOCAL_SETTINGS_MTIME
    LOCAL_SETTINGS_CACHE = None
    LOCAL_SETTINGS_MTIME = None


def _get_int_setting(name: str, default: int, *, minimum: int = 1) -> int:
    """获取整数类型配置项，若解析失败则返回默认值，并确保不小于 minimum。"""
    raw_value = _get_setting(name, str(default)).strip()
    try:
        parsed = int(raw_value)
    except ValueError:
        LOGGER.warning("Invalid integer setting %s=%r. Falling back to %s.", name, raw_value, default)
        parsed = default
    return max(minimum, parsed)


def _parse_cors_origins() -> List[str]:
    """解析 CORS 跨域来源列表，从环境变量 MY_TRAFFIC_CORS_ORIGINS 读取，支持逗号分隔。"""
    raw = os.getenv("MY_TRAFFIC_CORS_ORIGINS", "*").strip()
    if not raw:
        return ["*"]
    if raw == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


class PredictRequest(BaseModel):
    """
    交通流量预测请求的数据模型。

    Attributes:
        model_name: 模型名称，当前仅支持 "AGCRN"
        weights_path: 模型权重文件路径
        config_json_path: 可选的配置文件路径，用于覆盖默认参数
        generator_params: 交通数据生成器参数（用于运行时数据集模式）
        traffic_context: 交通上下文信息（如拥堵指数、平均车速等）
        runtime_overrides: 运行时配置覆盖项
        dataset_name: 数据集名称，默认 "PEMSD4"
        sample_offset: 测试集样本偏移量，0 表示最后一个样本
        runtime_dataset_name: 自定义运行时数据集名称
        horizon_steps: 预测步数（None 则使用模型默认值）
        single_step: 是否仅返回单步预测结果
        keep_runtime_dataset: 是否保留运行时生成的数据集文件
    """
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
    """
    LLM 交通指挥决策请求的数据模型。

    Attributes:
        congestion_metrics: 拥堵指标字典（如 congestion_index、avg_speed_kmh 等）
        predicted_series: 可选的预测流量序列，用于计算优化曲线
        horizon_steps: 预测步数，若不指定则从 predicted_series 推断
        include_prompt_preview: 是否在响应中包含发送给 LLM 的提示词
    """
    congestion_metrics: Dict[str, Any] = Field(default_factory=dict)
    predicted_series: Optional[Any] = None
    horizon_steps: Optional[int] = None
    include_prompt_preview: bool = False


# 创建 FastAPI 应用实例
app = FastAPI(
    title="My Traffic System API",
    version="0.1.0",
    description="Provide traffic flow prediction and decision analysis services for frontend clients.",
)

# 配置 CORS 中间件，允许跨域请求
_cors_origins = _parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_user_path(path_str: str) -> Path:
    """将用户提供的路径字符串解析为绝对路径，相对路径基于仓库根目录。"""
    path = Path(path_str)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _flatten_config(config_data: Dict[str, Any]) -> Dict[str, Any]:
    """将嵌套的配置字典展平为一级结构，去除保留键并将 info 子字典合并。"""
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
    """加载可选的 JSON 配置文件，若路径为 None 则返回空字典。"""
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
    """构建运行时数据集名称：优先使用用户指定名称，否则自动生成带随机后缀的名称。"""
    if request.runtime_dataset_name:
        return request.runtime_dataset_name.strip()
    token = uuid4().hex[:8].upper()
    return f"API_RUNTIME_{request.model_name.upper()}_{token}"


def _normalize_model_name(model_name: str) -> str:
    """将模型名称转为大写并验证是否在支持列表中，不支持则抛出 400 异常。"""
    name = model_name.strip().upper()
    if name not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model_name '{model_name}'. Supported models: {sorted(SUPPORTED_MODELS)}",
        )
    return name


def _safe_metric_float(value: Any) -> Optional[float]:
    """安全地将值转换为浮点数，非有限数（NaN/Inf）或类型错误时返回 None。"""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(parsed):
        return None
    return float(parsed)


def _find_evaluation_csv(model_name: str, dataset_name: str, weights_path: Path) -> Optional[Path]:
    """
    查找模型评估结果的 CSV 文件。

    搜索策略：
    1. 先在权重文件同目录下查找 .json 配置快照，提取 exp_id 后在缓存目录中定位
    2. 按文件名模式匹配 {model}_{dataset}.csv
    3. 在运行时缓存和遗留缓存两个目录中搜索
    """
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
    """
    从评估 CSV 行数据构建模型指标摘要。

    计算各指标（MAE、RMSE、MAPE、R2、EVAR）的平均值和最后一个预测步的值。

    Args:
        rows: CSV 文件的所有行（每行一个预测步的指标）
        source_csv: CSV 文件路径，用于记录来源
    Returns:
        包含平均指标和最终步指标的字典
    """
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
    """加载模型评估指标（带缓存），返回指标摘要字典或 None。"""
    cache_key = f"{model_name}|{dataset_name}|{weights_path.resolve()}"
    if cache_key in MODEL_METRICS_CACHE:
        return MODEL_METRICS_CACHE[cache_key]

    evaluation_csv = _find_evaluation_csv(model_name, dataset_name, weights_path)
    if evaluation_csv is None or not evaluation_csv.exists():
        MODEL_METRICS_CACHE[cache_key] = None
        return None

    try:
        with evaluation_csv.open("r", encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
    except OSError:
        MODEL_METRICS_CACHE[cache_key] = None
        return None

    summary = _build_model_metrics_summary(rows, evaluation_csv)
    MODEL_METRICS_CACHE[cache_key] = summary
    return summary


def _export_runtime_dataset(
    runtime_dataset_name: str,
    merged_overrides: Dict[str, Any],
    generator_params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    使用 TrafficGenerator 生成合成交通数据集并导出为标准文件格式。

    Args:
        runtime_dataset_name: 运行时数据集名称
        merged_overrides: 合并后的配置覆盖项
        generator_params: 数据生成器参数
    Returns:
        包含 generator、generated 数据和导出路径的字典
    """
    try:
        generator = TrafficGenerator(**generator_params)
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid generator_params: {exc}") from exc
    except ValueError as exc:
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
    """构建运行时推理所需的配置参数，强制设置 batch_size=1 且不缓存数据集。"""
    other_args = dict(merged_overrides)
    other_args["gpu"] = bool(other_args.get("gpu", False))
    other_args["cache_dataset"] = False
    other_args["batch_size"] = 1
    other_args["pad_with_last_sample"] = False
    other_args["saved_model"] = False
    return other_args


def _candidate_state_dict_variants(state_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    生成 state_dict 的多个变体，尝试去除不同前缀（module.、model.、module.model.）。

    用于兼容不同训练框架保存的权重格式。
    """
    variants = [state_dict]
    if all(isinstance(key, str) for key in state_dict.keys()):
        if any(key.startswith("module.") for key in state_dict.keys()):
            variants.append({key[len("module."):]: value for key, value in state_dict.items()})
        if any(key.startswith("model.") for key in state_dict.keys()):
            variants.append({key[len("model."):]: value for key, value in state_dict.items()})
        if any(key.startswith("module.model.") for key in state_dict.keys()):
            variants.append({key[len("module.model."):]: value for key, value in state_dict.items()})
    return variants


def _extract_state_dict_from_checkpoint(checkpoint: Any) -> List[Dict[str, Any]]:
    """
    从 checkpoint 中提取 state_dict 字典。

    支持多种 checkpoint 格式：元组/列表、包含 model_state_dict 键的字典、
    以及直接是 state_dict 的字典。
    """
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
    """
    将权重文件加载到 PyTorch 模型中。

    尝试多种 checkpoint 格式和 key 前缀变体，直到成功匹配。
    若全部失败则抛出 400 异常。

    Args:
        model: 目标 PyTorch 模型
        weights_path: 权重文件路径
        strict: 是否严格匹配 state_dict 键名
    Returns:
        权重文件格式标识（如 ".pt"、"state_dict"）
    """
    if not weights_path.exists():
        raise HTTPException(status_code=404, detail=f"Weights file not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location="cpu")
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
    """获取测试数据加载器的最后一个 batch（遍历整个迭代器）。"""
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
    """执行模型推理，返回预测张量。DCRNN 需要额外传入 teacher forcing 参数。"""
    with torch.no_grad():
        model.eval()
        if model_name == "DCRNN":
            return model.predict(batch, None)
        return model.predict(batch)


def _prediction_timestamps(generated: Dict[str, Any], output_window: int, slice_steps: int) -> List[str]:
    """从生成数据的时间索引中提取预测步的时间戳列表（ISO 8601 格式）。"""
    timestamps = generated["timestamps"][-output_window:]
    sliced = timestamps[:slice_steps]
    return [ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in sliced]


def _input_window_timestamps(generated: Dict[str, Any], input_window: int, output_window: int) -> List[str]:
    """从生成数据的时间索引中提取输入窗口的时间戳列表。"""
    timestamps = generated["timestamps"][-(input_window + output_window): -output_window]
    return [ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in timestamps]


def _cleanup_runtime_dataset(dataset_dir: Path) -> None:
    """清理运行时生成的数据集目录。"""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """安全地将任意值转换为浮点数，转换失败时返回默认值。"""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _infer_horizon_steps(request: LLMDecisionRequest) -> int:
    """从请求中推断预测步数：优先从 predicted_series 形状推断，其次使用 horizon_steps 参数。"""
    if request.predicted_series is not None:
        array = np.asarray(request.predicted_series, dtype=float)
        if array.ndim >= 1 and array.shape[0] > 0:
            return int(array.shape[0])
    if request.horizon_steps is not None and int(request.horizon_steps) > 0:
        return int(request.horizon_steps)
    return 2


def _peak_period_label(value: Any) -> str:
    """将高峰时段标识转换为中文标签。"""
    raw_value = str(value or "当前时段").strip()
    return PEAK_PERIOD_LABELS.get(raw_value, raw_value or "当前时段")


def _localize_congestion_metrics(congestion_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """将拥堵指标中的英文字段本地化为中文（如高峰时段标签）。"""
    localized_metrics = dict(congestion_metrics)
    if "peak_period" in localized_metrics:
        localized_metrics["peak_period"] = _peak_period_label(localized_metrics.get("peak_period"))
    return localized_metrics


def _build_traffic_commander_prompt(
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
) -> Dict[str, str]:
    """
    构建发送给 LLM 的交通指挥调度提示词。

    包含系统提示（角色定义和输出格式要求）和用户提示（当前拥堵指标）。
    要求 LLM 返回严格的 JSON 格式，包含 command_level、strategy_summary 等字段。

    Args:
        congestion_metrics: 当前拥堵指标字典
        horizon_steps: 预测步数，决定 optimized_adjustments 数组长度
    Returns:
        包含 system_prompt 和 user_prompt 的字典
    """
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
    """
    根据拥堵指标估算综合拥堵评分（0-100 分）。

    综合考虑拥堵指数、平均车速、排队长度、交叉口饱和度、
    事故数量和延误指数，按加权公式计算。
    """
    congestion_index = _safe_float(congestion_metrics.get("congestion_index"), 0.0)
    avg_speed_kmh = _safe_float(congestion_metrics.get("avg_speed_kmh"), 35.0)
    queue_length = _safe_float(congestion_metrics.get("queue_length"), 0.0)
    saturation = _safe_float(congestion_metrics.get("intersection_saturation"), 0.75)
    incident_count = _safe_float(congestion_metrics.get("incident_count"), 0.0)
    delay_index = _safe_float(congestion_metrics.get("delay_index"), 1.0)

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
    """根据拥堵评分确定响应等级：>=75 红色，>=55 橙色，>=35 黄色，其余绿色。"""
    if score >= 75.0:
        return "red"
    if score >= 55.0:
        return "orange"
    if score >= 35.0:
        return "yellow"
    return "green"


def _normalize_command_level(value: Any, score: Optional[float] = None) -> str:
    """
    将响应等级值规范化为标准英文枚举。

    支持英文原始值、中文别名和自动降级（根据评分推断）。
    """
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
    """将响应等级转换为中文标签。"""
    normalized = _normalize_command_level(command_level)
    return COMMAND_LEVEL_LABELS.get(normalized, "黄色")


def _build_adjustments(score: float, horizon_steps: int) -> List[float]:
    """
    根据拥堵评分生成预测曲线的削减系数序列。

    拥堵越严重，削减系数越低（即对流量的削减越大）。
    系数从起始值线性递减到终止值，长度等于 horizon_steps。
    """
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
    """
    生成本地模拟的交通指挥决策（LLM 不可用时的容灾方案）。

    根据拥堵指标自动计算响应等级、策略摘要、行动方案、公众引导和风险控制措施。
    """
    score = _estimate_congestion_score(congestion_metrics)
    command_level = _command_level_from_score(score)
    hotspots = congestion_metrics.get("hotspots") or congestion_metrics.get("hotspot_regions") or []
    if isinstance(hotspots, list):
        hotspot_text = "、".join(map(str, hotspots[:3])) if hotspots else "核心拥堵走廊"
    else:
        hotspot_text = str(hotspots)

    peak_period = _peak_period_label(congestion_metrics.get("peak_period", "当前时段"))
    incident_count = int(_safe_float(congestion_metrics.get("incident_count"), 0))
    avg_speed_kmh = round(_safe_float(congestion_metrics.get("avg_speed_kmh"), 35.0), 1)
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
    """读取环境变量并解析为布尔值（1/true/yes/on 均视为 True）。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _mask_secret(secret: str) -> str:
    """对 API Key 等敏感字符串进行脱敏处理，仅保留前缀和后缀若干字符。"""
    cleaned = secret.strip()
    if not cleaned:
        return "(unset)"

    prefix_len = 7 if cleaned.startswith("sk-") and len(cleaned) > 11 else min(4, len(cleaned))
    suffix_len = 4 if len(cleaned) > prefix_len + 4 else max(0, len(cleaned) - prefix_len)
    if suffix_len <= 0:
        return f"{cleaned[:prefix_len]}***"
    return f"{cleaned[:prefix_len]}***{cleaned[-suffix_len:]}"


def _strip_markdown_code_fence(text: str) -> str:
    """去除 LLM 返回文本中的 Markdown 代码围栏标记（```json ... ```）。"""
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
    """将值规范化为字符串列表，若为空则返回 fallback。"""
    if isinstance(value, list):
        normalized = [str(item).strip() for item in value if str(item).strip()]
        if normalized:
            return normalized
    elif isinstance(value, str) and value.strip():
        return [value.strip()]
    return fallback


def _normalize_adjustments(adjustments: Any, horizon_steps: int) -> List[float]:
    """
    规范化 LLM 返回的调整系数数组。

    将每个值裁剪到 [0.7, 1.0] 范围，不足 horizon_steps 长度时用最后一个值填充。
    """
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
    """
    规范化 LLM 返回的决策结果。

    处理字符串或字典格式的输入，提取并规范化 command_level、strategy_summary、
    action_plan、public_guidance、risk_controls 和 optimized_adjustments 等字段。
    """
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
    """构建发送给 LLM API 的请求体，包含系统消息和用户消息。"""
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
    """构建模拟 LLM 调用结果（用于容灾降级或强制模拟模式）。"""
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
    """
    调用指定的大语言模型提供商 API。

    若调用失败（网络错误、HTTP 错误、JSON 解析错误等），自动降级为本地模拟决策。

    Args:
        provider_label: 提供商名称（用于日志）
        api_key: API 密钥
        model_name: 模型名称
        api_url: API 端点 URL
        timeout_seconds: 请求超时时间（秒）
        prompt_package: 包含 system_prompt 和 user_prompt 的字典
        congestion_metrics: 拥堵指标
        horizon_steps: 预测步数
    Returns:
        包含 provider、model、decision 等字段的结果字典
    """
    masked_api_key = _mask_secret(api_key)
    payload = _build_llm_request_payload(prompt_package, model_name)
    request_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    LOGGER.info(
        "Calling %s API. model=%s url=%s timeout=%ss api_key=%s",
        provider_label,
        model_name,
        api_url,
        timeout_seconds,
        masked_api_key,
    )
    request = urllib_request.Request(
        api_url,
        data=request_body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib_request.urlopen(request, timeout=timeout_seconds) as response:
            raw_response = response.read().decode("utf-8")
        response_json = json.loads(raw_response)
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
    except urllib_error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        fallback_reason = f"{provider_label} API HTTP {exc.code}: {error_body[:400]}"
    except urllib_error.URLError as exc:
        fallback_reason = f"Failed to reach {provider_label} API: {exc.reason}"
    except HTTPException as exc:
        fallback_reason = f"{provider_label} response parse failed: {exc.detail}"
    except json.JSONDecodeError as exc:
        fallback_reason = f"{provider_label} API returned invalid JSON: {exc}"
    except Exception as exc:
        fallback_reason = f"Unexpected {provider_label} API error: {type(exc).__name__}: {exc}"

    LOGGER.warning(
        "%s API call failed; falling back to mock. model=%s api_key=%s reason=%s",
        provider_label,
        model_name,
        masked_api_key,
        fallback_reason,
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
    """
    LLM API 调用的入口函数。

    根据配置选择提供商（DeepSeek 或通义千问），按优先级尝试调用。
    若强制模拟模式开启、API Key 未配置或调用失败，均降级为本地模拟决策。
    """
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
    """将结构化决策结果转换为可读的中文策略文本。"""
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
    """
    将优化调整系数应用于预测序列。

    optimized_curve[t] = predicted_series[t] * adjustments[t]

    Args:
        predicted_series: 原始预测序列
        adjustments: 调整系数列表
    Returns:
        优化后的预测序列，若输入为 None 则返回 None
    """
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
    """
    使用运行时生成的数据集进行预测（遗留模式）。

    流程：生成合成数据 -> 导出标准格式 -> 加载数据集和模型 -> 执行推理。
    推理完成后自动清理临时数据集（除非 keep_runtime_dataset=True）。
    """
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
    """
    使用持久化推理引擎进行预测。

    持久化引擎在首次请求时加载模型和数据集，后续请求直接复用，
    避免重复加载开销。支持场景参数注入和交通上下文调整。
    """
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


@app.post("/api/predict")
def predict(request: PredictRequest) -> Dict[str, Any]:
    """
    交通流量预测接口（POST /api/predict）。

    根据模型名称选择持久化引擎或运行时数据集模式进行推理，
    支持场景参数注入和单步/多步预测。

    Args:
        request: 预测请求体
    Returns:
        包含预测结果、时间戳、KPI 快照、空间热力图等的响应字典
    """
    model_name = _normalize_model_name(request.model_name)
    weights_path = _resolve_user_path(request.weights_path)

    config_overrides = _load_optional_config_json(request.config_json_path)
    merged_overrides = {**config_overrides, **request.runtime_overrides}

    try:
        if model_name in PERSISTENT_MODELS:
            response = _predict_with_persistent_engine(request, model_name, weights_path, merged_overrides)
        else:
            response = _predict_with_runtime_dataset(request, model_name, weights_path, merged_overrides)
        _persist_prediction_nonblocking(request, response)
        return response
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Prediction request failed.")
        try:
            record_service_log("predict_request", "ERROR", f"Prediction failed: {exc}")
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.get("/api/history")
def history(limit: int = 12) -> Dict[str, Any]:
    """
    历史记录查询接口（GET /api/history）。

    Args:
        limit: 每类记录返回的最大条数，默认 12
    Returns:
        包含预测记录、决策记录和服务日志的字典
    """
    try:
        return {
            "success": True,
            **query_history_records(limit),
        }
    except Exception as exc:
        LOGGER.exception("History request failed.")
        try:
            record_service_log("history_request", "ERROR", f"History query failed: {exc}")
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"History query failed: {exc}") from exc


@app.post("/api/llm_decision")
def llm_decision(request: LLMDecisionRequest) -> Dict[str, Any]:
    """
    LLM 交通指挥决策接口（POST /api/llm_decision）。

    调用大语言模型（或本地模拟）根据拥堵指标生成交通管控策略，
    包含响应等级、行动方案、公众引导、风险控制和优化调整系数。

    Args:
        request: LLM 决策请求体
    Returns:
        包含策略文本、结构化策略、优化曲线等的响应字典
    """
    congestion_metrics = _localize_congestion_metrics(request.congestion_metrics or {})
    horizon_steps = _infer_horizon_steps(request)
    prompt_package = _build_traffic_commander_prompt(congestion_metrics, horizon_steps)
    llm_result = _call_llm_api(prompt_package, congestion_metrics, horizon_steps)
    decision = dict(llm_result["decision"])
    strategy_text = _build_strategy_text(decision)
    optimized_adjustments = decision["optimized_adjustments"]
    optimized_curve = _apply_adjustments_to_series(request.predicted_series, optimized_adjustments)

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
    if request.include_prompt_preview:
        response["prompt_preview"] = prompt_package
    _persist_decision_nonblocking(request, response)
    return response


# 直接运行时启动 uvicorn 服务器
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("MY_TRAFFIC_API_HOST", "0.0.0.0")
    port = int(os.getenv("MY_TRAFFIC_API_PORT", "8000"))
    uvicorn.run("my_traffic_system.api_server:app", host=host, port=port, reload=False)
