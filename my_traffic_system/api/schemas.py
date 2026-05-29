"""
API 请求/响应模型定义。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# 默认持久化数据集
DEFAULT_PERSISTENT_DATASET = "PEMSD4"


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


class ApiResponse(BaseModel, Generic[T]):
    """统一 API 响应结构。"""
    success: bool = True
    code: int = 200
    data: Optional[T] = None
    error: Optional[ErrorDetail] = None
    request_id: str = ""


class ErrorDetail(BaseModel):
    """错误详情。"""
    code: str
    message: str
    detail: Optional[Any] = None
